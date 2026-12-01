# -*- coding: utf-8 -*-
"""Fast generation with new checkpoint - 200 DDIM steps, kl=0.7/20"""
from __future__ import absolute_import, division, print_function
import warnings; warnings.filterwarnings("ignore")
import os, sys
_RUN_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_RUN_DIR))
if _PROJECT_DIR not in sys.path: sys.path.insert(0, _PROJECT_DIR)
if _RUN_DIR not in sys.path: sys.path.insert(0, _RUN_DIR)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch, numpy as np, time
from lib.config_loader import ConfigLoader
from lib.condition import build_conditions
from TSlib.lib.dataloader import real_data_loading, full_real_data_loading
from modules.model import CTD_Mamba_Diff

data_name = sys.argv[1] if len(sys.argv) > 1 else 'etth1'
_BASE = os.path.dirname(os.path.abspath(__file__))
opt = ConfigLoader(os.path.join(_BASE, 'config', f'{data_name}.conf'))
train_data, val_data, test_data, train_data_g = real_data_loading(data_name, getattr(opt, 'feature_mode'))
ori_data = train_data_g
_, _, _, train_data_g_full, _, _ = full_real_data_loading(data_name)
conditions = build_conditions(data_name, ori_data=train_data_g_full)
condition_tensor = torch.tensor(conditions, dtype=torch.float32)
if condition_tensor.shape[0] != ori_data.shape[0]:
    idx = np.random.choice(condition_tensor.shape[0], ori_data.shape[0], replace=True)
    condition_tensor = condition_tensor[idx]

print(f"[INFO] Loading model with new checkpoint...")
model = CTD_Mamba_Diff(opt, ori_data)
ckpt = os.path.join(_PROJECT_DIR, 'output', data_name, 'checkpoint', "CTD_Mamba_best.pth")
model.load_state_dict(torch.load(ckpt, map_location=model.device), strict=False)
condition_tensor = condition_tensor.to(model.device)

generate_times = getattr(opt, 'generate_times', 4)
synthetic_list = []
for i in range(generate_times):
    t0 = time.time()
    batch = model.generation_ddim(
        num_samples=ori_data.shape[0], conditions=condition_tensor,
        ddim_steps=None, eta=0.0,
        kl_correction=True, kl_last_steps=20, kl_scale=0.5,
    )
    elapsed = time.time() - t0
    print(f"  Batch {i+1}/{generate_times} | {elapsed:.1f}s")
    synthetic_list.append(batch)

synthetic_data = torch.cat(synthetic_list, axis=0).numpy()
save_dir = os.path.join(_RUN_DIR, 'output', data_name)
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, f'{data_name}.npy')
np.save(save_path, synthetic_data)
print(f"[INFO] Saved: {save_path}, shape={synthetic_data.shape}")
print(f"[INFO] mean={synthetic_data.mean():.6f}, std={synthetic_data.std():.6f}")
