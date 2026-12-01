# -*- coding: utf-8 -*-
"""Generate data with specified KL params: python gen_with_kl.py <dataset> <kl_scale> <kl_last_steps>"""
from __future__ import absolute_import, division, print_function
import warnings; warnings.filterwarnings("ignore")
import os, sys
_RUN_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_RUN_DIR))
if _PROJECT_DIR not in sys.path: sys.path.insert(0, _PROJECT_DIR)
if _RUN_DIR not in sys.path: sys.path.insert(0, _RUN_DIR)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch, numpy as np
from lib.config_loader import ConfigLoader
from lib.condition import build_conditions
from TSlib.lib.dataloader import real_data_loading, full_real_data_loading
from modules.model import CTD_Mamba_Diff

data_name = sys.argv[1]
kl_scale = float(sys.argv[2])
kl_last_steps = int(sys.argv[3])
eta = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
_BASE = os.path.dirname(os.path.abspath(__file__))
config_map = {
    'etth1': 'etth1.conf', 'etth2': 'etth2.conf',
    'AirQuality(bj)': 'AirQuality(bj).conf', 'AirQuality(Italian)': 'AirQuality(Italian).conf',
}
if data_name in config_map:
    config_path = os.path.join(_BASE, 'config', config_map[data_name])
elif data_name in ["FD001", "FD002", "FD003", "FD004"]:
    config_path = os.path.join(_BASE, 'config', 'C-MAPSS.conf')
else:
    config_path = os.path.join(_BASE, 'config', 'etth1.conf')
opt = ConfigLoader(config_path)

train_data, val_data, test_data, train_data_g = real_data_loading(data_name, getattr(opt, 'feature_mode'))
ori_data = train_data_g
_, _, _, train_data_g_full, _, _ = full_real_data_loading(data_name)
conditions = build_conditions(data_name, ori_data=train_data_g_full)
condition_tensor = torch.tensor(conditions, dtype=torch.float32)
if condition_tensor.shape[0] != ori_data.shape[0]:
    idx = np.random.choice(condition_tensor.shape[0], ori_data.shape[0], replace=True)
    condition_tensor = condition_tensor[idx]

model = CTD_Mamba_Diff(opt, ori_data)
ckpt = os.path.join(_PROJECT_DIR, 'output', data_name, 'checkpoint', "CTD_Mamba_best.pth")
model.load_state_dict(torch.load(ckpt, map_location=model.device), strict=False)
print(f"[INFO] Loaded checkpoint: {ckpt}")

condition_tensor = condition_tensor.to(model.device)
synthetic_list = []
for i in range(getattr(opt, 'generate_times', 4)):
    print(f"  Batch {i+1}...")
    batch = model.generation_ddim(
        num_samples=ori_data.shape[0], conditions=condition_tensor,
        ddim_steps=None, eta=eta, kl_correction=True,
        kl_last_steps=kl_last_steps, kl_scale=kl_scale,
    )
    synthetic_list.append(batch)

synthetic_data = torch.cat(synthetic_list, axis=0).numpy()
save_dir = os.path.join(_PROJECT_DIR, 'model', 'CTD_Mamba_Diff', 'output', data_name)
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, f'{data_name}.npy')
np.save(save_path, synthetic_data)
print(f"[INFO] Saved: {save_path}, shape={synthetic_data.shape}")

from scipy.stats import wasserstein_distance
w = wasserstein_distance(ori_data.reshape(-1), synthetic_data.reshape(-1))
print(f"[INFO] Wasserstein={w:.6f}, std_ratio={synthetic_data.std()/ori_data.std():.4f}")
