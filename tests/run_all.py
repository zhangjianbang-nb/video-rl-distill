"""测试总入口：逐个模块运行全部测试（无 pytest 依赖）。

用法：
  cd /Users/whu/workspace/ai_workspace/video-rl-distill-20261222
  PYTHONPATH=src /Users/whu/ComfyUI/venv/bin/python tests/run_all.py
"""
import sys
import traceback

MODULES = [
    ("test_math", ["test_identities_point_mass", "test_interpolate_and_target", "test_dmd_weight", "test_sample_t"]),
    ("test_model", ["test_forward_backward", "test_determinism"]),
    ("test_rewards", ["test_motion_magnitude", "test_laplacian_and_jerk", "test_dataset_and_composite_reward"]),
    ("test_samplers", ["test_ode_sampler_shape", "test_sde_logprob_consistency", "test_grpo_trainer", "test_dmd_trainer", "test_pcm_trainer"]),
    ("test_e2e", ["test_e2e_pipeline"]),
    ("test_quant", ["test_fake_quant_grid_bound", "test_ste_gradient_passes_identity", "test_surgery_and_state_dict_compat", "test_qat_micro_train"]),
    ("test_realdata", ["test_filter_and_mix_pure", "test_dedup_same_content", "test_real_dataset_if_available", "test_real_pretrain_if_available"]),
    ("test_wan", ["test_wan_tiny_forward", "test_wan_loader_roundtrip", "test_wan_rope_rotation"]),
]


def main():
    failed = []
    passed = 0
    for mod_name, test_names in MODULES:
        try:
            mod = __import__(mod_name)
        except Exception:
            print(f"FAIL import {mod_name}")
            traceback.print_exc()
            failed.append(mod_name)
            continue
        for name in test_names:
            fn = getattr(mod, name, None)
            if fn is None:
                print(f"FAIL missing {mod_name}.{name}")
                failed.append(f"{mod_name}.{name}")
                continue
            try:
                fn()
                passed += 1
            except Exception:
                print(f"FAIL {mod_name}.{name}")
                traceback.print_exc()
                failed.append(f"{mod_name}.{name}")
    print("-" * 60)
    print(f"通过 {passed} / {passed + len(failed)}")
    if failed:
        print("失败项: " + ", ".join(failed))
        sys.exit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
