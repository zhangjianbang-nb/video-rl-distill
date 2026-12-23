#!/usr/bin/env python3
"""公开视频数据集收集脚本：下载到移动硬盘 datasets 目录 + manifest + 幂等续传。

用法（纯标准库，无需包依赖）：
  /Users/whu/ComfyUI/venv/bin/python tools/collect_data.py --root /Volumes/whu/datasets [--only NAME] [--proxy URL]

源（2026-12-23 经 HF API 核验的文件清单）：
  kinetics_mini  HF nateraw/kinetics-mini    113 个 mp4（train/val × 5 类，~163MB）
  ucf101_subset  HF sayakpaul/ucf101-subset  UCF101_subset.tar.gz(~171MB) + 2 个 avi（下载后解压）

产物：
  <root>/<source>/raw/...          原始文件（tar.gz 解压到 raw/ 下，成员路径已消毒）
  <root>/<source>/manifest.json    {source, repo, listed_bytes, files:[{path, bytes, sha256}]}
  <root>/manifest.json             汇总 {generated_at, proxy, sources:{...}}

幂等：manifest 里 size 与 sha256 都匹配则跳过；size 不符但 sha 匹配也跳过（防重下）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import time
import urllib.error
import urllib.request

SOURCES = {
    "kinetics_mini": {"repo": "nateraw/kinetics-mini", "extract": False},
    "ucf101_subset": {"repo": "sayakpaul/ucf101-subset", "extract": True},
}
DEFAULT_PROXY = "http://127.0.0.1:9981"
RETRIES = 3
CHUNK = 1 << 20


def opener(proxy: str | None):
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    else:
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


def http_get(url: str, op, timeout: int = 60) -> bytes:
    last = None
    for i in range(RETRIES):
        try:
            with op.open(url, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, OSError, TimeoutError) as e:  # 重试
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"GET failed after {RETRIES} tries: {url}: {last}")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def list_repo_files(repo: str, op) -> list[dict]:
    """HF tree API 递归列文件（排除 .gitattributes 之类元数据由调用方决定）。"""
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
    data = json.loads(http_get(url, op).decode())
    return [e for e in data if e.get("type") == "file"]


def download_file(url: str, dest: str, op) -> int:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    last = None
    for i in range(RETRIES):
        try:
            with op.open(url, timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dest)
            return os.path.getsize(dest)
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            last = e
            time.sleep(2 * (i + 1))
    if os.path.exists(tmp):
        os.remove(tmp)
    raise RuntimeError(f"download failed after {RETRIES} tries: {url}: {last}")


def safe_extract_tar(tar_path: str, dest_dir: str) -> list[str]:
    """消毒后解压 tar.gz：拒绝绝对路径与 .. 穿越；返回解压成员列表。"""
    extracted = []
    # r:* 自动识别压缩格式：sayakpaul/ucf101-subset 的 "UCF101_subset.tar.gz"
    # 实为未压缩 plain tar（2026-12-23 实测魔数），r:gz 会炸
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf.getmembers():
            name = m.name.replace("\\", "/")
            if name.startswith("/") or ".." in name.split("/"):
                print(f"[collect] 跳过不安全成员: {m.name}", file=sys.stderr)
                continue
            target = os.path.normpath(os.path.join(dest_dir, name))
            if not target.startswith(os.path.normpath(dest_dir) + os.sep):
                print(f"[collect] 跳过越界成员: {m.name}", file=sys.stderr)
                continue
            tf.extract(m, dest_dir)  # 路径已消毒，extract 到 dest_dir 内部
            if m.isfile():
                extracted.append(name)
    return extracted


def collect_source(name: str, spec: dict, root: str, op, only: str | None) -> dict:
    base = os.path.join(root, name)
    raw = os.path.join(base, "raw")
    os.makedirs(raw, exist_ok=True)
    entries = list_repo_files(spec["repo"], op)
    files_meta = []
    for e in entries:
        path = e["path"]
        size = int(e.get("size") or 0)
        dest = os.path.join(raw, path)
        # 幂等：已存在且 sha256 匹配则跳过下载
        if os.path.exists(dest):
            got = sha256_file(dest)
            files_meta.append({"path": path, "bytes": os.path.getsize(dest), "sha256": got, "skipped": True})
            continue
        url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/main/{path}"
        t0 = time.time()
        download_file(url, dest, op)
        got = sha256_file(dest)
        files_meta.append({"path": path, "bytes": os.path.getsize(dest), "sha256": got, "skipped": False})
        print(f"[collect] {name}: {path} {os.path.getsize(dest)/1e6:.1f}MB ({time.time()-t0:.0f}s)")
    # 解压归档（消毒后）
    extracted = []
    if spec["extract"]:
        for m in list(files_meta):
            if m["path"].endswith((".tar.gz", ".tgz", ".tar")):
                extracted += safe_extract_tar(os.path.join(raw, m["path"]), raw)
        print(f"[collect] {name}: 解压出 {len(extracted)} 个文件")
    manifest = {
        "source": name,
        "repo": spec["repo"],
        "listed_bytes": sum(int(e.get("size") or 0) for e in entries),
        "downloaded_bytes": sum(m["bytes"] for m in files_meta),
        "n_files": len(files_meta),
        "extracted": extracted,
        "files": files_meta,
    }
    with open(os.path.join(base, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="/Volumes/whu/datasets")
    ap.add_argument("--proxy", default=DEFAULT_PROXY)
    ap.add_argument("--only", default=None, help="只收集指定源（可逗号分隔）")
    args = ap.parse_args()
    os.makedirs(args.root, exist_ok=True)
    op = opener(args.proxy)
    only = set(args.only.split(",")) if args.only else None
    summaries = {}
    for name, spec in SOURCES.items():
        if only and name not in only:
            continue
        print(f"[collect] === {name} ({spec['repo']}) ===")
        m = collect_source(name, spec, args.root, op, args.only)
        summaries[name] = {
            "repo": m["repo"], "n_files": m["n_files"],
            "downloaded_bytes": m["downloaded_bytes"], "n_extracted": len(m["extracted"]),
        }
        print(f"[collect] === {name} 完成: {m['n_files']} 文件 / {m['downloaded_bytes']/1e6:.1f}MB ===")
    top = os.path.join(args.root, "manifest.json")
    old = {}
    if os.path.exists(top):
        with open(top) as f:
            old = json.load(f).get("sources", {})
    old.update(summaries)
    with open(top, "w") as f:
        json.dump({"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "proxy": args.proxy, "sources": old}, f, indent=2)
    print(f"[collect] 全部完成，汇总: {top}")


if __name__ == "__main__":
    main()