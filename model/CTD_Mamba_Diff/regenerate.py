# -*- coding: utf-8 -*-
"""使用固定KL correction重新生成数据（加载已有checkpoint）"""
from __future__ import absolute_import, division, print_function
import warnings
warnings.filterwarnings("ignore")

import os
import sys

_RUN_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.abspath(os.path.join(_RUN_DIR, '..', '..'))  # go up from model/CTD_Mamba_Diff -> model -> root
if _PROJECT_DIR not in sys.path: sys.path.insert(0, _PROJECT_DIR)
if _RUN_DIR not in sys.path: sys.path.insert(0, _RUN_DIR)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from lib.config_loader import ConfigLoader
from lib.condition import build_conditions
from TSlib.lib.dataloader import real_data_loading, full_real_data_loading
from modules.model import CTD_Mamba_Diff
import torch
import numpy as np
import random


def set_seed(seed=3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def regenerate(data_name, _ROOT, kl_last_steps=200, kl_scale=0.3, kl_correction=True, eta=0.0, strict_loading=True):
    _BASE = os.path.dirname(os.path.abspath(__file__))  # model/CTD_Mamba_Diff
    config_map = {
        'etth1': 'etth1.conf', 'etth2': 'etth2.conf',
        'AirQuality(bj)': 'AirQuality(bj).conf',
        'AirQuality(Italian)': 'AirQuality(Italian).conf',
    }
    if data_name in config_map:
        opt = ConfigLoader(os.path.join(_BASE, 'config', config_map[data_name]))
    elif data_name == "FD001":
        opt = ConfigLoader(os.path.join(_BASE, 'config', 'C-MAPSS.conf'))
    else:
        print(f"Unknown dataset: {data_name}")
        return

    set_seed(getattr(opt, 'seed', 3407))
    print(f"[DATASET] {data_name}")

    # Load data
    train_data, val_data, test_data, train_data_g = real_data_loading(data_name, opt.feature_mode)
    ori_data = train_data_g
    print(f"[INFO] 训练数据形状: {ori_data.shape}")

    # Build conditions
    _, _, _, train_data_g_full, _, _ = full_real_data_loading(data_name)
    conditions = build_conditions(data_name, ori_data=train_data_g_full)
    condition_tensor = torch.tensor(conditions, dtype=torch.float32)
    if condition_tensor.shape[0] != ori_data.shape[0]:
        idx = np.random.choice(condition_tensor.shape[0], ori_data.shape[0], replace=True)
        condition_tensor = condition_tensor[idx]
    print(f"[INFO] 条件数据形状: {condition_tensor.shape}")

    # Initialize model
    model = CTD_Mamba_Diff(opt, ori_data)

    # Load checkpoint (try multiple possible locations)
    ckpt_dir = getattr(opt, 'checkpoint_dir', f'./output/{data_name}/checkpoint')
    ckpt_candidates = [
        os.path.join(_BASE, ckpt_dir, 'CTD_Mamba_best.pth'),                         # model/CTD_Mamba_Diff/output/...
        os.path.join(_ROOT, ckpt_dir, 'CTD_Mamba_best.pth'),       # E:/GenDataCode/output/...
        os.path.join(_BASE, 'sensitivity_results', data_name, 'ctd_m4_d1000_s8', 'checkpoint', 'CTD_Mamba_best.pth'),
    ]
    ckpt_path = None
    for p in ckpt_candidates:
        if os.path.exists(p):
            ckpt_path = p
            break
    if ckpt_path is None:
        print(f"[ERROR] Checkpoint not found for {data_name}")
        return

    state_dict = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(state_dict, strict=strict_loading)
    model.to(model.device)
    model.eval()
    print(f"[INFO] Loaded checkpoint: {ckpt_path}")
    print(f"[INFO] KL correction: enabled={kl_correction}, kl_last_steps={kl_last_steps}, kl_scale={kl_scale}, eta={eta}")

    # Regenerate
    generate_times = getattr(opt, 'generate_times', 4)
    original_condition = condition_tensor.to(model.device)
    synthetic_list = []

    for i in range(generate_times):
        print(f"[INFO] Generating batch {i+1}/{generate_times}...")
        batch_data = model.generation_ddim(
            num_samples=ori_data.shape[0], conditions=original_condition,
            kl_correction=kl_correction,
            kl_last_steps=kl_last_steps,
            kl_scale=kl_scale,
            eta=eta,
        )
        synthetic_list.append(batch_data)

    synthetic_data = torch.cat(synthetic_list, axis=0)
    synthetic_data_np = synthetic_data.cpu().detach().numpy()

    # Stats
    real_flat = ori_data.reshape(-1)
    fake_flat = synthetic_data_np.reshape(-1)
    print(f"[INFO] 真实数据: mean={real_flat.mean():.6f}, std={real_flat.std():.6f}")
    print(f"[INFO] 生成数据: mean={fake_flat.mean():.6f}, std={fake_flat.std():.6f}")
    print(f"[INFO] Std ratio: {fake_flat.std() / real_flat.std():.4f}")

    # Save to standard path (model/CTD_Mamba_Diff/output/{data_name}/{data_name}.npy)
    save_dir = os.path.join(_BASE, 'output', data_name)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{data_name}.npy")
    np.save(save_path, synthetic_data_np)
    print(f"[INFO] Saved to {save_path}")
    print(f"[INFO] Shape: {synthetic_data_np.shape}")
    print()


if __name__ == "__main__":
    # Per-dataset KL params (tune to minimize std ratio)
    kl_config = {
        'etth1':            {'eta': 0.0, 'kl_correction': True, 'kl_last_steps': 200, 'kl_scale': 0.3},
        'etth2':            {'eta': 0.0, 'kl_correction': True, 'kl_last_steps': 200, 'kl_scale': 0.3},
        'FD001':            {'eta': 0.0, 'kl_correction': True, 'kl_last_steps': 200, 'kl_scale': 0.3},
        'AirQuality(Italian)': {'eta': 0.0, 'kl_correction': True, 'kl_last_steps': 200, 'kl_scale': 0.3},
        'AirQuality(bj)':   {'eta': 0.0, 'kl_correction': True, 'kl_last_steps': 200, 'kl_scale': 0.3},
    }
    for ds, params in kl_config.items():
        regenerate(ds, _ROOT=_PROJECT_DIR, **params)
