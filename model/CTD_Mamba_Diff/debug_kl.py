# -*- coding: utf-8 -*-
"""Debug KL correction — test if it's actually being applied."""
from __future__ import absolute_import, division, print_function
import os, sys
_BASE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_BASE, '..', '..'))
for p in [_PROJ, _BASE]:
    if p not in sys.path: sys.path.insert(0, p)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from lib.config_loader import ConfigLoader
from lib.condition import build_conditions
from TSlib.lib.dataloader import real_data_loading, full_real_data_loading
from modules.model import CTD_Mamba_Diff
import torch, numpy as np, random

def set_seed(seed=3407):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)

data_name = 'AirQuality(bj)'
opt = ConfigLoader(os.path.join(_BASE, 'config', 'AirQuality(bj).conf'))
set_seed(getattr(opt, 'seed', 3407))

train_data, val_data, test_data, train_data_g = real_data_loading(data_name, opt.feature_mode)
ori_data = train_data_g
_, _, _, train_data_g_full, _, _ = full_real_data_loading(data_name)
conditions = build_conditions(data_name, ori_data=train_data_g_full)
condition_tensor = torch.tensor(conditions, dtype=torch.float32)
if condition_tensor.shape[0] != ori_data.shape[0]:
    idx = np.random.choice(condition_tensor.shape[0], ori_data.shape[0], replace=True)
    condition_tensor = condition_tensor[idx]

model = CTD_Mamba_Diff(opt, ori_data)
ckpt_path = os.path.join(_BASE, 'output', data_name, 'checkpoint', 'CTD_Mamba_best.pth')
if not os.path.exists(ckpt_path):
    ckpt_path = os.path.join(_PROJ, 'output', data_name, 'checkpoint', 'CTD_Mamba_best.pth')
print(f"Loading checkpoint: {ckpt_path}")
state_dict = torch.load(ckpt_path, map_location='cpu')
model.load_state_dict(state_dict, strict=True)
model.to(model.device)
model.eval()

# Test: generate with/without KL correction, track KL
print("\n=== Test 1: KL correction ON (kl_last_steps=500, kl_scale=0.5) ===")
out1, kl_traj1, corr_traj1, kl_feat1 = model.generation_ddim(
    num_samples=16, conditions=condition_tensor[:16].to(model.device),
    kl_correction=True, kl_last_steps=500, kl_scale=0.5, track_kl=True,
)
print(f"Generation stats: mean={out1.mean():.4f}, std={out1.std():.4f}")
print(f"KL steps recorded: {len(kl_traj1)}")
print(f"KL div range: [{min(kl_traj1):.6f}, {max(kl_traj1):.6f}]")
print(f"Correction range: [{min(corr_traj1):.6f}, {max(corr_traj1):.6f}]")
print(f"First 5 KL values: {[f'{x:.4f}' for x in kl_traj1[:5]]}")
print(f"Last 5 KL values: {[f'{x:.4f}' for x in kl_traj1[-5:]]}")
print(f"First 5 corr values: {[f'{x:.4f}' for x in corr_traj1[:5]]}")

# Also test etth1
print("\n\n=== Test etth1 for comparison ===")
data_name2 = 'etth1'
opt2 = ConfigLoader(os.path.join(_BASE, 'config', 'etth1.conf'))
train_data2, _, _, train_data_g2 = real_data_loading(data_name2, opt2.feature_mode)
_, _, _, full2, _, _ = full_real_data_loading(data_name2)
cond2 = build_conditions(data_name2, ori_data=full2)
ct2 = torch.tensor(cond2, dtype=torch.float32)
if ct2.shape[0] != train_data_g2.shape[0]:
    idx = np.random.choice(ct2.shape[0], train_data_g2.shape[0], replace=True)
    ct2 = ct2[idx]
model2 = CTD_Mamba_Diff(opt2, train_data_g2)
ckpt2 = os.path.join(_BASE, 'output', data_name2, 'checkpoint', 'CTD_Mamba_best.pth')
sd2 = torch.load(ckpt2, map_location='cpu')
model2.load_state_dict(sd2, strict=True)
model2.to(model2.device)
model2.eval()
print(f"Loaded: {ckpt2}")
out_e1, kl_e1, corr_e1, _ = model2.generation_ddim(
    num_samples=16, conditions=ct2[:16].to(model2.device),
    kl_correction=True, kl_last_steps=500, kl_scale=0.3, track_kl=True,
)
print(f"etth1 KL range: [{min(kl_e1):.6f}, {max(kl_e1):.6f}]")
print(f"etth1 corr range: [{min(corr_e1):.6f}, {max(corr_e1):.6f}]")
print(f"etth1 gen: mean={out_e1.mean():.4f}, std={out_e1.std():.4f}")

print("\n=== Test 2: KL correction OFF ===")
out2 = model.generation_ddim(
    num_samples=16, conditions=condition_tensor[:16].to(model.device),
    kl_correction=False, track_kl=False,
)
print(f"Generation stats: mean={out2.mean():.4f}, std={out2.std():.4f}")

print("\n=== Test 3: Strong KL (kl_last_steps=1000) ===")
out3, kl_traj3, corr_traj3, _ = model.generation_ddim(
    num_samples=16, conditions=condition_tensor[:16].to(model.device),
    kl_correction=True, kl_last_steps=1000, kl_scale=1.0, track_kl=True,
)
print(f"Generation stats: mean={out3.mean():.4f}, std={out3.std():.4f}")
print(f"KL steps: {len(kl_traj3)}, KL range: [{min(kl_traj3):.6f}, {max(kl_traj3):.6f}]")

# Compare outputs
if isinstance(out3, tuple): out3_t = out3[0]
else: out3_t = out3
print(f"\n=== Comparison ===")
print(f"Out1 vs Out2 differ: {not torch.allclose(out1, out2, rtol=1e-3)}")
print(f"Out1 vs Out3 differ: {not torch.allclose(out1, out3_t, rtol=1e-3)}")
print(f"Out2 vs Out3 differ: {not torch.allclose(out2, out3_t, rtol=1e-3)}")
print("DONE")
