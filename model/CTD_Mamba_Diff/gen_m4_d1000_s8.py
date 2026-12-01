# -*- coding: utf-8 -*-
"""加载 m4_d1000_s8 checkpoint（旧版MLP VAE架构），生成数据"""
from __future__ import absolute_import, division, print_function
import warnings; warnings.filterwarnings("ignore")
import os, sys, torch, numpy as np, random

_RUN_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.abspath(os.path.join(_RUN_DIR, '..', '..'))
if _PROJECT_DIR not in sys.path: sys.path.insert(0, _PROJECT_DIR)
if _RUN_DIR not in sys.path: sys.path.insert(0, _RUN_DIR)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch.nn as nn
from lib.config_loader import ConfigLoader
from lib.condition import build_conditions
from TSlib.lib.dataloader import real_data_loading, full_real_data_loading
from modules.model import CTD_Mamba_Diff
from modules.basic import ConditionEncoder, RMSNorm

data_name = sys.argv[1] if len(sys.argv) > 1 else 'etth1'
_BASE = _RUN_DIR
config_map = {
    'etth1': 'etth1.conf', 'etth2': 'etth2.conf',
    'AirQuality(bj)': 'AirQuality(bj).conf',
    'AirQuality(Italian)': 'AirQuality(Italian).conf',
}
if data_name in config_map:
    opt = ConfigLoader(os.path.join(_BASE, 'config', config_map[data_name]))
elif data_name == "FD001":
    opt = ConfigLoader(os.path.join(_BASE, 'config', 'C-MAPSS.conf'))

# Override VAE config to match old checkpoint
opt.vae_latent_dim = 32
opt.vae_hidden_dim = 128
opt.condition_vae_ckpt = ""  # prevent auto-load in __init__

# Seed
seed = getattr(opt, 'seed', 3407)
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed); torch.backends.cudnn.deterministic = True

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

# ====== 旧版 MLP VAE（匹配 m4_d1000_s8 checkpoint 架构）======
class OldSeqConditionCVAE(nn.Module):
    def __init__(self, condition_dim, latent_dim=32, hidden_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim
        self.encoder = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.mu_layer = nn.Linear(hidden_dim, latent_dim)
        self.logvar_layer = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, condition_dim)
        )
    def encode(self, c):
        feat = self.encoder(c)
        return self.mu_layer(feat), torch.clamp(self.logvar_layer(feat), -4, 4)
    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
    def decode(self, z):
        return self.decoder(z)

# Create model
model = CTD_Mamba_Diff(opt, ori_data)

# Replace condition_vae with old MLP version
old_vae = OldSeqConditionCVAE(
    condition_dim=opt.condition_dim,
    latent_dim=opt.vae_latent_dim,
    hidden_dim=opt.vae_hidden_dim,
)
model.condition_vae = old_vae
model.vae_loaded = True  # tell model to use VAE encode path (not direct_cond_proj)

# Load checkpoint
ckpt_path = os.path.join(_BASE, 'sensitivity_results', data_name, 'ctd_m4_d1000_s8', 'checkpoint', 'CTD_Mamba_best.pth')
if not os.path.exists(ckpt_path):
    # fallback to main output
    ckpt_path = os.path.join(_BASE, 'output', data_name, 'checkpoint', 'CTD_Mamba_best.pth')

state_dict = torch.load(ckpt_path, map_location='cpu')
missing, unexpected = model.load_state_dict(state_dict, strict=False)
print(f"[INFO] Loaded checkpoint: {ckpt_path}")
print(f"[INFO] Missing keys: {missing}")
print(f"[INFO] Unexpected keys: {unexpected}")

model.to(model.device)
model.eval()

# Generate
generate_times = getattr(opt, 'generate_times', 4)
condition_tensor = condition_tensor.to(model.device)
synthetic_list = []

for i in range(generate_times):
    print(f"[INFO] Generating batch {i+1}/{generate_times}...")
    batch = model.generation_ddim(
        num_samples=ori_data.shape[0], conditions=condition_tensor,
        eta=0.0, kl_correction=False,
    )
    synthetic_list.append(batch)

synthetic_data = torch.cat(synthetic_list, axis=0).cpu().detach().numpy()

# Stats
real_f = ori_data.reshape(-1); fake_f = synthetic_data.reshape(-1)
print(f"[INFO] 真实数据: mean={real_f.mean():.6f}, std={real_f.std():.6f}")
print(f"[INFO] 生成数据: mean={fake_f.mean():.6f}, std={fake_f.std():.6f}")
print(f"[INFO] Std ratio: {fake_f.std() / real_f.std():.4f}")

# Save
save_dir = os.path.join(_BASE, 'output', data_name)
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, f"{data_name}.npy")
np.save(save_path, synthetic_data)
print(f"[INFO] Saved to {save_path}, shape: {synthetic_data.shape}")
