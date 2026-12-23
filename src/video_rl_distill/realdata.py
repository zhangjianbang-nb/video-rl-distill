"""真实视频数据层：manifest → 解码 → 统计 → 筛选 → 多源配比 → drop-in 替换 ToyVideoDataset。

数据存放约定（用户令 2026-12-23）：公开数据集统一收集到移动硬盘
`/Volumes/whu/datasets/<source>/raw/` + `<source>/manifest.json`（由
`tools/collect_data.py` 产出）。本模块在其上做四件事：

  1. 解码：PyAV 读 mp4/avi → 均匀采 T 帧 → 双线性缩放到 H×W → 像素归一到 [-1, 1]，
     形状 (T, 3, H, W)，与玩具数据完全同布局；解码结果缓存到 <source>/clips.pt；
  2. 筛选：逐 clip 统计运动幅度（相邻帧平均绝对差）/ 锐度（拉普拉斯方差）/ 帧数，
     按 MixConfig.filter 阈值淘汰坏 clip（静止/糊/过短），统计落盘 <source>/stats.json；
  3. 去重：内容指纹（下采样量化）跨源去重，同视频落两份（下载兜底 vs tar 解压）时
     只留首个，MixConfig.dedup 控制；剔除清单进质检报告（qc_report.duplicates）；
  4. 配比：按 MixConfig.weights 对各源加权采样（源内均匀），sample_batch /
     sample_conditions 实现与 ToyVideoDataset 相同接口，因此 pretrain/rl/distill/
     eval/qat 全管线零改动即可切换真实数据。

真实 clip 没有指令条件，cond 由 clip 自身统计**派生**（布局与玩具一致，7 维）：
  [palette one-hot(4), speed_norm, cosθ, sinθ]
  - palette one-hot：clip 全帧平均颜色最近的玩具调色板（色彩族代理）；
  - speed_norm：实测运动幅度映射到 [0.05, 0.35]（与玩具速度域同域，标定后
    motion 奖励的语义 = 「生成视频的运动要跟上该 clip 实测运动」）；
  - cosθ/sinθ = 0：真实 clip 无指令方向（如实披露）。
calibrate() 在真实 clip 上重标 motion_gain / palette_target，使 CompositeReward
的自标定框架原样工作。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F

from .data import PALETTES, blob_mean_color, mean_color, motion_magnitude
from .rewards import laplacian_variance

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}


def _palette_reps() -> torch.Tensor:
    """每个玩具调色板的代表色 = 两色逐元素均值 → (P, 3)。"""
    return torch.tensor([[(x + y) / 2 for x, y in zip(a, b)] for a, b in PALETTES])


@dataclass
class RealDataConfig:
    """与 ToyDataConfig 同形接口（evaluate/generate 读 ds.cfg.T/H/W/n_palettes）。"""

    T: int = 8
    H: int = 32
    W: int = 32
    n_palettes: int = 4


@dataclass
class FilterConfig:
    min_motion: float = 0.002   # 相邻帧平均绝对差下限（淘汰静止/准静止）
    min_sharp: float = 1e-5     # 拉普拉斯方差下限（淘汰全糊）
    min_frames: int = 8         # 源视频帧数下限（采不出 T 帧不淘汰但记录）


@dataclass
class MixConfig:
    weights: dict = field(default_factory=lambda: {"kinetics_mini": 0.6, "ucf101_subset": 0.4})
    filter: FilterConfig = field(default_factory=FilterConfig)
    dedup: bool = True  # 内容指纹去重（同视频落两份时只留首个）
    seed: int = 0

    @classmethod
    def from_json(cls, path: str) -> "MixConfig":
        with open(path) as f:
            d = json.load(f)
        filt = d.get("filter", {})
        return cls(weights=d.get("weights", {}), filter=FilterConfig(**filt),
                   dedup=bool(d.get("dedup", True)), seed=int(d.get("seed", 0)))


# ---------------- 解码与统计 ----------------
def decode_clip(path: str, T: int, H: int, W: int) -> tuple[torch.Tensor, int]:
    """解码一个视频 clip → (T, 3, H, W) ∈ [-1,1] 与源帧数。PyAV 后端。"""
    import av

    frames = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24"))  # (H, W, 3) uint8, RGB
    n = len(frames)
    if n == 0:
        raise ValueError(f"empty video: {path}")
    # 均匀采 T 帧（不足则边界重复，筛选阶段按 min_frames 淘汰）
    idx = torch.linspace(0, n - 1, T).round().long().clamp(0, n - 1).tolist()
    x = torch.stack([torch.from_numpy(frames[i]).permute(2, 0, 1).float() / 127.5 - 1.0 for i in idx])
    x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
    return x.clamp(-1, 1), n


def clip_stats(x: torch.Tensor) -> dict:
    """逐 clip 统计：运动幅度 / 锐度 / 平均颜色（与奖励分量同定义）。"""
    xb = x.unsqueeze(0)
    return {
        "motion": motion_magnitude(xb).item(),
        "sharp": laplacian_variance(xb).item(),
        # clip 全帧平均颜色 (3,)：对 T/H/W 求均值、保留通道（mean_color 是 4 维接口，不适用）
        "color_mean": x.mean(dim=(0, 2, 3)).tolist(),
    }


def apply_filter(stats: list[dict], fcfg: FilterConfig) -> list[bool]:
    """筛选掩码：motion/sharp 达阈值且源帧数足够（n_frames 记在 stats 里，缺失时不卡）。"""
    keep = []
    for s in stats:
        ok = s["motion"] >= fcfg.min_motion and s["sharp"] >= fcfg.min_sharp
        if "n_frames" in s:
            ok = ok and s["n_frames"] >= fcfg.min_frames
        keep.append(ok)
    return keep


def content_fingerprint(x: torch.Tensor) -> tuple:
    """内容指纹：时/空下采样到 8×8×3 后量化到 0.1 —— 同内容不同编码/路径的近似重复判据。

    去重只用于「同一视频落两份」的场景（下载兜底 vs tar 解压），不用于语义相似检测。
    """
    k = max(1, min(x.shape[-1], x.shape[-2]) // 4)
    pooled = F.avg_pool2d(x.permute(1, 0, 2, 3), kernel_size=k)  # (3, T, h, w)
    return tuple(pooled.flatten().round(decimals=1).tolist())


# ---------------- 数据集 ----------------
class RealVideoDataset:
    """真实 clip 数据集：drop-in 替换 ToyVideoDataset（sample_batch/sample_conditions/calibrate）。"""

    def __init__(self, root: str, mix: MixConfig | None = None, cfg: RealDataConfig | None = None, verbose: bool = True):
        self.root = root
        self.cfg = cfg or RealDataConfig()
        self.mix = mix or MixConfig()
        self.verbose = verbose
        self._calibrated = False
        self.motion_gain: float = 1.0
        self.palette_target = torch.zeros(self.cfg.n_palettes, 3)
        self.clips: list[dict] = []       # 筛选后的 clip：{path, source, x, cond_idx...}
        self.report: dict = {}
        self.source_stats: dict[str, list] = {}  # 每源全量统计（含 error/被淘汰明细，供质检报告）
        self._load()

    # ---------- 加载：manifest → 解码缓存 → 统计 → 筛选 ----------
    def _source_dirs(self) -> list[tuple[str, str]]:
        out = []
        for name in sorted(os.listdir(self.root)):
            base = os.path.join(self.root, name)
            if os.path.isdir(base) and os.path.exists(os.path.join(base, "manifest.json")):
                out.append((name, os.path.join(base, "raw")))
        return out

    def _enumerate(self, raw_dir: str) -> list[str]:
        found = []
        for dirpath, _dirs, files in os.walk(raw_dir):
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() in VIDEO_EXTS:
                    found.append(os.path.join(dirpath, fn))
        return found

    def _load(self) -> None:
        self.clips = []
        per_source: dict[str, dict] = {}
        for name, raw_dir in self._source_dirs():
            paths = self._enumerate(raw_dir)
            if not paths:
                continue
            stats_path = os.path.join(self.root, name, "stats.json")
            clips_pt = os.path.join(self.root, name, "clips.pt")
            stats = None
            stack = None
            if os.path.exists(stats_path) and os.path.exists(clips_pt):
                with open(stats_path) as f:
                    cached = json.load(f)
                blob = torch.load(clips_pt, map_location="cpu", weights_only=False)
                if cached.get("paths") == paths and blob.get("paths") == paths:
                    stats, stack = cached["stats"], blob["stack"]
            if stats is None:
                tensors = []
                stats = []
                for p in paths:
                    try:
                        x, n = decode_clip(p, self.cfg.T, self.cfg.H, self.cfg.W)
                    except Exception as e:  # 坏文件：记录并跳过（不静默）
                        stats.append({"path": p, "motion": 0.0, "sharp": 0.0, "n_frames": 0, "error": str(e)})
                        tensors.append(None)
                        continue
                    s = clip_stats(x)
                    s.update({"path": p, "n_frames": n})
                    stats.append(s)
                    tensors.append(x)
                stack = torch.stack([t for t in tensors if t is not None])
                os.makedirs(os.path.dirname(stats_path), exist_ok=True)
                with open(stats_path, "w") as f:
                    json.dump({"paths": paths, "stats": stats, "filter": asdict(self.mix.filter)}, f, indent=2)
                torch.save({"paths": paths, "stack": stack}, clips_pt)
            keep = apply_filter(stats, self.mix.filter)
            self.source_stats[name] = stats
            n_raw = sum(1 for s in stats if "error" not in s)
            per_source[name] = {
                "n_raw": len(paths), "n_decodable": n_raw, "n_kept": sum(keep),
                "n_dropped": sum(1 for k in keep if not k),
                "drop_motion": sum(1 for s, k in zip(stats, keep) if not k and s["motion"] < self.mix.filter.min_motion),
                "drop_sharp": sum(1 for s, k in zip(stats, keep) if not k and s["sharp"] < self.mix.filter.min_sharp),
                "drop_frames": sum(1 for s, k in zip(stats, keep) if not k and s.get("n_frames", 99) < self.mix.filter.min_frames),
            }
            # 收集保留的 clip（张量栈与 stats 同序：跳过坏文件但索引指针仍前进）
            ti = 0
            for s, k in zip(stats, keep):
                if "error" in s:
                    continue
                if k:
                    self.clips.append({"path": s["path"], "source": name, "x": stack[ti]})
                ti += 1
        # 去重环节：跨源按内容指纹去重，同内容只留首个（下载兜底平铺副本 vs tar 解压嵌套版）
        self.dups_removed: list[tuple[str, str]] = []
        if self.mix.dedup:
            seen: dict[tuple, str] = {}
            uniq = []
            for c in self.clips:
                fp = content_fingerprint(c["x"])
                if fp in seen:
                    self.dups_removed.append((seen[fp], c["path"]))
                else:
                    seen[fp] = c["path"]
                    uniq.append(c)
            for kept_path, dup_path in self.dups_removed:
                for name in per_source:
                    if dup_path.startswith(os.path.join(self.root, name)):
                        per_source[name]["n_kept"] -= 1
                        per_source[name]["n_dropped"] += 1
                        per_source[name]["drop_dup"] = per_source[name].get("drop_dup", 0) + 1
            self.clips = uniq
        for name in sorted(per_source):
            ps = per_source[name]
            if self.verbose:
                print(f"[realdata] {name}: raw={ps['n_raw']} kept={ps['n_kept']} "
                      f"dropped={ps['n_dropped']} (motion {ps['drop_motion']} / sharp {ps['drop_sharp']} / "
                      f"frames {ps['drop_frames']} / dup {ps.get('drop_dup', 0)})")
        if not self.clips:
            raise FileNotFoundError(f"{self.root} 下没有可用 clip（先跑 tools/collect_data.py）")
        self._assign_palette()
        kept_sources = {c["source"] for c in self.clips}
        self.weights = {s: w for s, w in self.mix.weights.items() if s in kept_sources}
        if not self.weights:
            raise ValueError(f"mix weights 与可用源无交集: {list(self.mix.weights)} vs {sorted(kept_sources)}")
        self.report = {"filter": asdict(self.mix.filter), "per_source": per_source,
                       "weights_used": self.weights, "n_clips": len(self.clips),
                       "dedup": self.mix.dedup, "n_dups_removed": len(self.dups_removed)}

    def _assign_palette(self) -> None:
        """palette one-hot：clip 平均颜色最近的玩具调色板代表色（两色均值）。"""
        reps = _palette_reps()  # (P, 3)
        for c in self.clips:
            cm = torch.tensor(clip_stats(c["x"])["color_mean"])
            c["pal_idx"] = int((cm - reps).pow(2).sum(dim=1).argmin())

    # ---------- 标定（真实 clip 上重标 motion_gain / palette_target / speed_norm） ----------
    def calibrate(self, device: torch.device) -> None:
        if self._calibrated:
            return
        motions = torch.tensor([clip_stats(c["x"])["motion"] for c in self.clips])
        m_max = motions.max().clamp_min(1e-6)
        speeds = 0.05 + 0.30 * (motions / m_max)  # 映射到玩具速度域 [0.05, 0.35]
        conds = []
        for c, sp in zip(self.clips, speeds):
            oh = torch.zeros(self.cfg.n_palettes)
            oh[c["pal_idx"]] = 1.0
            conds.append(torch.cat([oh, sp.unsqueeze(0), torch.zeros(2)]))
        self.conds = torch.stack(conds)
        self.speed_norm = speeds
        mean_speed = speeds.mean().clamp_min(1e-6)
        self.motion_gain = (motions.mean() / mean_speed).item()
        # palette_target：各 palette 的真实 clip 光斑区域平均颜色均值
        colors = torch.stack([blob_mean_color(c["x"].unsqueeze(0)).flatten() for c in self.clips])
        reps = _palette_reps()
        for p in range(self.cfg.n_palettes):
            mask = torch.tensor([c["pal_idx"] == p for c in self.clips])
            self.palette_target[p] = colors[mask].mean(dim=0) if mask.any() else reps[p]
        self.palette_target = self.palette_target.to(device)
        self._calibrated = True

    # ---------- 与 ToyVideoDataset 同接口 ----------
    def sample_conditions(self, batch: int, device: torch.device, generator: torch.Generator | None = None) -> tuple[torch.Tensor, dict]:
        self.calibrate(device)
        idx = self._sample_indices(batch, generator)
        return self.conds[idx].to(device), {}

    def sample_batch(self, batch: int, device: torch.device, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        self.calibrate(device)
        idx = self._sample_indices(batch, generator)
        x0 = torch.stack([self.clips[i]["x"] for i in idx.tolist()]).to(device)
        return x0, self.conds[idx].to(device)

    def _sample_indices(self, batch: int, generator: torch.Generator | None) -> torch.Tensor:
        """配比采样：先按源权重抽源（源内均匀），再抽 clip。"""
        names = list(self.weights)
        probs = torch.tensor([self.weights[n] for n in names], dtype=torch.float32)
        probs = probs / probs.sum()
        src = torch.multinomial(probs, batch, replacement=True, generator=generator)
        idx = []
        offsets, counts = {}, {}
        pos = 0
        for n in names:
            offsets[n] = pos
            counts[n] = sum(1 for c in self.clips if c["source"] == n)
            pos += counts[n]
        for s in src.tolist():
            n = names[s]
            idx.append(offsets[n] + int(torch.randint(0, counts[n], (1,), generator=generator)))
        return torch.tensor(idx)

    def stats_report(self, n_draws: int = 1000) -> dict:
        """筛选 + 配比报告：各源保留/淘汰计数与加权抽样的实现占比。"""
        gen = torch.Generator().manual_seed(self.mix.seed)
        names = list(self.weights)
        counts = {n: 0 for n in names}
        for _ in range(n_draws):
            idx = self._sample_indices(1, gen)
            counts[self.clips[idx[0]]["source"]] += 1
        realized = {n: counts[n] / n_draws for n in names}
        rep = dict(self.report)
        rep["realized_shares"] = realized
        rep["weights_requested"] = self.weights
        return rep

    def qc_report(self, n_draws: int = 1000) -> dict:
        """全面质检报告：采集核对 → 清洗明细 → 质量分布 → 重复检测 → 配比实现。

        覆盖数据闭环每个阶段，输出可审计 JSON（cmd_data_report 落盘 data_qc_report.json）：
          collection  每源 manifest 记录 vs 磁盘实际（漏下载/多余文件核对）
          cleaning    解码失败清单 + 帧数不足清单 + 筛选淘汰明细（清洗阶段审计）
          quality     motion/sharp/frames 分布分位数（质检阶段审计）
          duplicates  去重动作审计：剔除清单 + 去重后训练集合指纹复核（应为 0 组）
          filter/mixing 阈值、保留/淘汰计数与配比实现占比
        """
        import time

        rep: dict = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "collection": {}, "cleaning": {}, "quality": {}, "duplicates": {},
            "filter": asdict(self.mix.filter),
        }
        # 1) 采集核对：manifest 记录 vs 磁盘实际
        for name, raw_dir in self._source_dirs():
            mpath = os.path.join(self.root, name, "manifest.json")
            manifest: dict = {}
            if os.path.exists(mpath):
                with open(mpath) as f:
                    manifest = json.load(f)
            disk = self._enumerate(raw_dir)
            rep["collection"][name] = {
                "manifest_files": manifest.get("n_files"),
                "manifest_downloaded_bytes": manifest.get("downloaded_bytes"),
                "manifest_extracted": len(manifest.get("extracted", [])),
                "disk_video_files": len(disk),
                "disk_video_bytes": sum(os.path.getsize(p) for p in disk),
            }
        # 2) 清洗明细：解码失败 + 帧数不足 + 筛选淘汰
        for name, stats in self.source_stats.items():
            errors = [{"path": s["path"], "error": s["error"]} for s in stats if "error" in s]
            short = [{"path": s["path"], "n_frames": s.get("n_frames")}
                     for s in stats if "error" not in s and s.get("n_frames", 0) < self.mix.filter.min_frames]
            keep = apply_filter(stats, self.mix.filter)
            dropped = [{"path": s["path"], "motion": round(s["motion"], 5), "sharp": round(s["sharp"], 6),
                        "n_frames": s.get("n_frames")}
                       for s, k in zip(stats, keep) if not k and "error" not in s]
            rep["cleaning"][name] = {
                "n_errors": len(errors), "error_list": errors,
                "n_short": len(short), "short_list": short,
                "n_dropped_filter": len(dropped), "dropped_list": dropped[:50],
            }
        # 3) 质量分布：motion/sharp/frames 分位数
        for name, stats in self.source_stats.items():
            ok = [s for s in stats if "error" not in s]

            def dist(key: str) -> dict | None:
                vals = sorted(float(s.get(key, 0.0)) for s in ok)
                if not vals:
                    return None
                t = torch.tensor(vals)
                q = [float(t.quantile(p)) for p in (0.05, 0.25, 0.5, 0.75, 0.95)]
                return {"min": vals[0], "p05": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p95": q[4], "max": vals[-1]}

            rep["quality"][name] = {"n": len(ok), "motion": dist("motion"), "sharp": dist("sharp"), "frames": dist("n_frames")}
        # 4) 重复检测：内容指纹（去重动作后复核 + 剔除清单）
        fingerprints: dict[tuple, list[str]] = {}
        for c in self.clips:
            fingerprints.setdefault(content_fingerprint(c["x"]), []).append(c["path"])
        dup_groups = [v for v in fingerprints.values() if len(v) > 1]
        rep["duplicates"] = {"dedup_enabled": self.mix.dedup,
                             "n_removed": len(self.dups_removed),
                             "removed_list": [{"kept": a, "dropped": b} for a, b in self.dups_removed[:50]],
                             "n_groups_remaining": len(dup_groups),
                             "groups_remaining": dup_groups[:20]}
        # 5) 筛选+配比
        rep.update({k: v for k, v in self.stats_report(n_draws).items()
                    if k in ("per_source", "n_clips", "realized_shares", "weights_requested")})
        return rep


def load_mix_config(path: str) -> MixConfig:
    return MixConfig.from_json(path)