# -*- coding: utf-8 -*-
"""Re-sweep KL params at full 1000 DDIM steps - testing top candidates only"""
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
print(f"[INFO] Loaded checkpoint")
condition_tensor = condition_tensor.to(model.device)

# Test candidates at full 1000 DDIM steps
candidates = [
    (0.0, 0, "no KL"),
    (0.1, 10, "low"), (0.2, 10, ""), (0.3, 10, ""),
    (0.1, 20, ""), (0.2, 20, ""), (0.3, 20, "mid"),
    (0.5, 20, ""), (0.7, 20, ""),
    (0.2, 50, ""), (0.3, 50, ""), (0.7, 50, ""),
]

print(f"\n{'='*70}")
print(f"KL Re-sweep at full DDIM {opt.diffusion_steps} steps")
print(f"{'='*70}")
results = []
for kl_scale, kl_last_steps, tag in candidates:
    if kl_scale == 0.0:
        use_kl = False
    else:
        use_kl = True
    with torch.no_grad():
        gen = model.generation_ddim(
            num_samples=ori_data.shape[0], conditions=condition_tensor,
            ddim_steps=None, eta=0.0,
            kl_correction=use_kl,
            kl_last_steps=kl_last_steps, kl_scale=kl_scale,
        )
    gen_np = gen.numpy()
    real_flat, gen_flat = ori_data.reshape(-1), gen_np.reshape(-1)
    w = wasserstein_distance(real_flat, gen_flat)
    sr = gen_np.std() / ori_data.std()
    results.append((kl_scale, kl_last_steps, w, sr))
    label = f"kl={kl_scale:.1f}/last={kl_last_steps:2d}" if kl_scale > 0 else "no KL      "
    print(f"  {label} | Wasserstein={w:.6f} | std_ratio={sr:.4f}")

print(f"\n{'='*70}")
print("Ranked by Wasserstein (lower is better):")
ranked = sorted(results, key=lambda x: x[2])
for i, (kl_scale, kl_last, w, sr) in enumerate(ranked):
    marker = " <<< BEST" if i == 0 else ""
    label = f"kl={kl_scale:.1f}/{kl_last:2d}" if kl_scale > 0 else "no KL     "
    print(f"  {i+1}. {label} | W={w:.6f} | std={sr:.4f}{marker}")

best = ranked[0]
print(f"\nBEST: kl_scale={best[0]}, kl_last_steps={best[1]}")

# Generate full 4x data with best
if best[0] > 0:
    kl_s, kl_l = best[0], best[1]
    print(f"\n[INFO] Generating final 4x data with kl_scale={kl_s}, kl_last_steps={kl_l}...")
    synthetic_list = []
    for i in range(getattr(opt, 'generate_times', 4)):
        print(f"  Batch {i+1}/4...")
        batch = model.generation_ddim(
            num_samples=ori_data.shape[0], conditions=condition_tensor,
            ddim_steps=None, eta=0.0, kl_correction=True,
            kl_last_steps=kl_l, kl_scale=kl_s,
        )
        synthetic_list.append(batch)
else:
    print(f"\n[INFO] Generating final 4x data without KL correction...")
    synthetic_list = []
    for i in range(getattr(opt, 'generate_times', 4)):
        print(f"  Batch {i+1}/4...")
        batch = model.generation_ddim(
            num_samples=ori_data.shape[0], conditions=condition_tensor,
            ddim_steps=None, eta=0.0, kl_correction=False,
        )
        synthetic_list.append(batch)

synthetic_data = torch.cat(synthetic_list, axis=0).numpy()
save_dir = os.path.join(_PROJECT_DIR, 'model', 'CTD_Mamba_Diff', 'output', data_name)
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, f'{data_name}.npy')
np.save(save_path, synthetic_data)
print(f"[INFO] Saved: {save_path}, shape={synthetic_data.shape}")
w_final, sr_final = wasserstein_distance(ori_data.reshape(-1), synthetic_data.reshape(-1)), synthetic_data.std()/ori_data.std()
print(f"[INFO] Final: Wasserstein={w_final:.6f}, std_ratio={sr_final:.4f}")
