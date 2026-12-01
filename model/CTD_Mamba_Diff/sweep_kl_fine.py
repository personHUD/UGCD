# -*- coding: utf-8 -*-
"""Fine KL sweep around kl_scale=0.7 at full 1000 DDIM steps"""
from __future__ import absolute_import, division, print_function
import warnings; warnings.filterwarnings("ignore")
import os, sys
_RUN_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_RUN_DIR))
if _PROJECT_DIR not in sys.path: sys.path.insert(0, _PROJECT_DIR)
if _RUN_DIR not in sys.path: sys.path.insert(0, _RUN_DIR)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch, numpy as np
from scipy.stats import wasserstein_distance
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

model = CTD_Mamba_Diff(opt, ori_data)
ckpt = os.path.join(_PROJECT_DIR, 'output', data_name, 'checkpoint', "CTD_Mamba_best.pth")
model.load_state_dict(torch.load(ckpt, map_location=model.device), strict=False)
condition_tensor = condition_tensor.to(model.device)

cl_scale = [0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]
cl_last = [15, 20, 25]

print(f"Fine KL sweep at full {opt.diffusion_steps} steps: {len(cl_scale)} scales x {len(cl_last)} steps")
results = []
for kl_s in cl_scale:
    for kl_l in cl_last:
        gen = model.generation_ddim(
            num_samples=ori_data.shape[0], conditions=condition_tensor,
            ddim_steps=None, eta=0.0, kl_correction=True,
            kl_last_steps=kl_l, kl_scale=kl_s,
        )
        gen_np = gen.numpy()
        w = wasserstein_distance(ori_data.reshape(-1), gen_np.reshape(-1))
        sr = gen_np.std() / ori_data.std()
        results.append((kl_s, kl_l, w, sr))
        print(f"  kl={kl_s:.2f}/{kl_l:2d} | W={w:.6f} | std={sr:.4f}")

print("\nRanked by Wasserstein:")
for i, (kl_s, kl_l, w, sr) in enumerate(sorted(results, key=lambda x: x[2])):
    marker = " <<< BEST" if i == 0 else ""
    print(f"  {i+1}. kl={kl_s:.2f}/{kl_l:2d} | W={w:.6f} | std={sr:.4f}{marker}")

best = sorted(results, key=lambda x: x[2])[0]
print(f"\nBEST: kl_scale={best[0]}, kl_last_steps={best[1]}")

# Generate 4x with best
synthetic_list = []
for i in range(getattr(opt, 'generate_times', 4)):
    batch = model.generation_ddim(
        num_samples=ori_data.shape[0], conditions=condition_tensor,
        ddim_steps=None, eta=0.0, kl_correction=True,
        kl_last_steps=best[1], kl_scale=best[0],
    )
    synthetic_list.append(batch)
synthetic_data = torch.cat(synthetic_list, axis=0).numpy()
save_dir = os.path.join(_PROJECT_DIR, 'model', 'CTD_Mamba_Diff', 'output', data_name)
os.makedirs(save_dir, exist_ok=True)
np.save(os.path.join(save_dir, f'{data_name}.npy'), synthetic_data)
w_final = wasserstein_distance(ori_data.reshape(-1), synthetic_data.reshape(-1))
print(f"[INFO] Final: W={w_final:.6f}, std={synthetic_data.std()/ori_data.std():.4f}")
