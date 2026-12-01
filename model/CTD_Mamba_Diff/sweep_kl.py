# -*- coding: utf-8 -*-
"""Sweep KL correction parameters to find optimal generation quality"""
from __future__ import absolute_import, division, print_function
import warnings
warnings.filterwarnings("ignore")

import os, sys
_RUN_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_RUN_DIR))
if _PROJECT_DIR not in sys.path: sys.path.insert(0, _PROJECT_DIR)
if _RUN_DIR not in sys.path: sys.path.insert(0, _RUN_DIR)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import numpy as np
from scipy.stats import wasserstein_distance

from lib.config_loader import ConfigLoader
from lib.condition import build_conditions
from TSlib.lib.dataloader import real_data_loading, full_real_data_loading
from modules.model import CTD_Mamba_Diff


def eval_generation_quality(real_data, gen_data):
    """Evaluate generation quality: Wasserstein distance + std ratio"""
    real_flat = real_data.reshape(-1)
    gen_flat = gen_data.reshape(-1)
    w_dist = wasserstein_distance(real_flat, gen_flat)
    std_ratio = gen_data.std() / real_data.std()
    return w_dist, std_ratio


def main():
    data_name = sys.argv[1] if len(sys.argv) > 1 else 'etth1'
    _BASE = os.path.dirname(os.path.abspath(__file__))
    config_map = {
        'etth1': 'etth1.conf',
        'etth2': 'etth2.conf',
        'AirQuality(bj)': 'AirQuality(bj).conf',
        'AirQuality(Italian)': 'AirQuality(Italian).conf',
    }
    if data_name in config_map:
        config_path = os.path.join(_BASE, 'config', config_map[data_name])
    elif data_name in ["FD001", "FD002", "FD003", "FD004"]:
        config_path = os.path.join(_BASE, 'config', 'C-MAPSS.conf')
    else:
        config_path = os.path.join(_BASE, 'config', 'etth1.conf')
    opt = ConfigLoader(config_path)

    # Load data
    train_data, val_data, test_data, train_data_g = real_data_loading(data_name, getattr(opt, 'feature_mode'))
    ori_data = train_data_g

    # Build conditions
    _, _, _, train_data_g_full, _, _ = full_real_data_loading(data_name)
    conditions = build_conditions(data_name, ori_data=train_data_g_full)
    condition_tensor = torch.tensor(conditions, dtype=torch.float32)
    if condition_tensor.shape[0] != ori_data.shape[0]:
        replace = condition_tensor.shape[0] < ori_data.shape[0]
        idx = np.random.choice(condition_tensor.shape[0], ori_data.shape[0], replace=replace)
        condition_tensor = condition_tensor[idx]

    # Initialize model
    model = CTD_Mamba_Diff(opt, ori_data)

    # Load checkpoint
    ckpt_path = getattr(opt, 'checkpoint_dir', './output/etth1/checkpoint')
    ckpt_file = os.path.join(ckpt_path, "CTD_Mamba_best.pth")
    if not os.path.exists(ckpt_file):
        # Try alternative path (when run from project root)
        ckpt_file = os.path.join(_PROJECT_DIR, 'output', data_name, 'checkpoint', "CTD_Mamba_best.pth")
    if not os.path.exists(ckpt_file):
        print(f"[ERROR] Checkpoint not found: {ckpt_file}")
        sys.exit(1)

    state_dict = torch.load(ckpt_file, map_location=model.device)
    model.load_state_dict(state_dict, strict=False)
    print(f"[INFO] Loaded checkpoint: {ckpt_file}")

    # Sweep params
    kl_scales = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
    kl_last_steps_list = [10, 20, 50]
    ddim_steps = 200  # use DDIM acceleration for speed

    condition_tensor = condition_tensor.to(model.device)
    results = []

    print(f"\n{'='*70}")
    print(f"KL Parameter Sweep: {len(kl_scales)} scales x {len(kl_last_steps_list)} steps = {len(kl_scales)*len(kl_last_steps_list)} combinations")
    print(f"{'='*70}")

    for kl_scale in kl_scales:
        for kl_last_steps in kl_last_steps_list:
            with torch.no_grad():
                gen = model.generation_ddim(
                    num_samples=ori_data.shape[0],
                    conditions=condition_tensor,
                    ddim_steps=ddim_steps,
                    eta=0.0,
                    kl_correction=True,
                    kl_last_steps=kl_last_steps,
                    kl_scale=kl_scale,
                )
            gen_np = gen.numpy()
            w_dist, std_ratio = eval_generation_quality(ori_data, gen_np)
            results.append((kl_scale, kl_last_steps, w_dist, std_ratio))
            print(f"  kl_scale={kl_scale:.1f}, kl_last_steps={kl_last_steps:2d} | "
                  f"Wasserstein={w_dist:.6f} | std_ratio={std_ratio:.4f} (ideal=1.0)")

    # Rank by Wasserstein distance
    print(f"\n{'='*70}")
    print("Ranked by Wasserstein (lower is better):")
    print(f"{'='*70}")
    ranked = sorted(results, key=lambda x: x[2])
    for i, (kl_scale, kl_last_steps, w_dist, std_ratio) in enumerate(ranked):
        marker = " <<< BEST" if i == 0 else ""
        print(f"  {i+1}. kl_scale={kl_scale:.1f}, kl_last_steps={kl_last_steps:2d} | "
              f"Wasserstein={w_dist:.6f} | std_ratio={std_ratio:.4f}{marker}")

    # Also rank by std_ratio closeness to 1.0
    print(f"\n{'='*70}")
    print("Ranked by std closeness to 1.0 (lower is better):")
    print(f"{'='*70}")
    ranked_std = sorted(results, key=lambda x: abs(x[3] - 1.0))
    for i, (kl_scale, kl_last_steps, w_dist, std_ratio) in enumerate(ranked_std):
        marker = " <<< BEST" if i == 0 else ""
        print(f"  {i+1}. kl_scale={kl_scale:.1f}, kl_last_steps={kl_last_steps:2d} | "
              f"Wasserstein={w_dist:.6f} | std_ratio={std_ratio:.4f}{marker}")

    # Pick best: lowest Wasserstein
    best = ranked[0]
    print(f"\n{'='*70}")
    print(f"BEST: kl_scale={best[0]}, kl_last_steps={best[1]}")
    print(f"      Wasserstein={best[2]:.6f}, std_ratio={best[3]:.4f}")
    print(f"{'='*70}")

    # Generate final data with best params (full quality, 1000 steps)
    print(f"\n[INFO] Generating final data with best params (DDIM {opt.diffusion_steps} steps, 4 batches)...")
    synthetic_list = []
    for i in range(getattr(opt, 'generate_times', 4)):
        print(f"  Batch {i+1}/4...")
        batch = model.generation_ddim(
            num_samples=ori_data.shape[0],
            conditions=condition_tensor,
            ddim_steps=None,  # full steps
            eta=0.0,
            kl_correction=True,
            kl_last_steps=best[1],
            kl_scale=best[0],
        )
        synthetic_list.append(batch)
    synthetic_data = torch.cat(synthetic_list, axis=0).numpy()

    # Save
    generated_data_dir = os.path.join(_PROJECT_DIR, 'model', 'CTD_Mamba_Diff', 'output', data_name)
    os.makedirs(generated_data_dir, exist_ok=True)
    save_path = os.path.join(generated_data_dir, f'{data_name}.npy')
    np.save(save_path, synthetic_data)
    print(f"[INFO] Saved final generated data: {save_path}")
    print(f"[INFO] Shape: {synthetic_data.shape}")

    w_final, std_final = eval_generation_quality(ori_data, synthetic_data)
    print(f"[INFO] Final quality: Wasserstein={w_final:.6f}, std_ratio={std_final:.4f}")


if __name__ == "__main__":
    main()
