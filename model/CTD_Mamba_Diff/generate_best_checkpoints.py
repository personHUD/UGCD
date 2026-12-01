# -*- coding: utf-8 -*-
"""Generate data using the best checkpoint for each dataset (determined by eval_all_checkpoints.py)"""
from __future__ import absolute_import, division, print_function
import warnings; warnings.filterwarnings("ignore")
import os, sys, re, torch, numpy as np, random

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

class OldSeqConditionCVAE(nn.Module):
    def __init__(self, condition_dim, latent_dim=32, hidden_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.encoder = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(),
        )
        self.mu_layer = nn.Linear(hidden_dim, latent_dim)
        self.logvar_layer = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, condition_dim),
        )
    def encode(self, c):
        feat = self.encoder(c)
        return self.mu_layer(feat), torch.clamp(self.logvar_layer(feat), -4, 4)
    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
    def decode(self, z):
        return self.decoder(z)

def parse_variant_params(variant_name, base_opt):
    params = {}
    m = re.search(r'm(\d+)', variant_name)
    params['mamba_num_layers'] = int(m.group(1)) if m else base_opt.mamba_num_layers
    d = re.search(r'd(\d+)', variant_name)
    params['diffusion_steps'] = int(d.group(1)) if d else base_opt.diffusion_steps
    s = re.search(r's(\d+)', variant_name)
    params['se_reduction'] = int(s.group(1)) if s else base_opt.se_reduction
    return params

# Best checkpoint configuration per dataset
BEST_CKPT_MAP = {
    'etth1': ('main', None),
    'etth2': ('main', None),
    'FD001': ('main', None),
    'AirQuality(bj)': ('main', None),
    'AirQuality(Italian)': ('ctd_m4_d1000_s16', 'sensitivity_results'),
}

config_map = {
    'etth1': 'etth1.conf', 'etth2': 'etth2.conf',
    'AirQuality(bj)': 'AirQuality(bj).conf',
    'AirQuality(Italian)': 'AirQuality(Italian).conf',
    'FD001': 'C-MAPSS.conf',
}

def generate_for_dataset(data_name, save_dir_root):
    random.seed(3407); np.random.seed(3407); torch.manual_seed(3407)

    base_config = ConfigLoader(os.path.join(_RUN_DIR, 'config', config_map[data_name]))
    feature_mode = getattr(base_config, 'feature_mode', 'M')
    print(f'\n========== Generating {data_name} (feature_mode={feature_mode}) ==========')

    # Load data
    train_data, val_data, test_data, train_data_g = real_data_loading(data_name, feature_mode)
    ori_data = train_data_g
    print(f'[DATA] Real shape: {ori_data.shape}')

    # Build conditions
    _, _, _, train_data_g_full, _, _ = full_real_data_loading(data_name)
    conditions = build_conditions(data_name, ori_data=train_data_g_full)
    condition_tensor = torch.tensor(conditions, dtype=torch.float32)
    if condition_tensor.shape[0] != ori_data.shape[0]:
        idx = np.random.choice(condition_tensor.shape[0], ori_data.shape[0], replace=True)
        condition_tensor = condition_tensor[idx]
    print(f'[DATA] Condition shape: {condition_tensor.shape}')

    # Determine checkpoint path and variant params
    label, subdir_raw = BEST_CKPT_MAP[data_name]
    if label == 'main':
        ckpt_path = os.path.join(_PROJECT_DIR, 'output', data_name, 'checkpoint', 'CTD_Mamba_best.pth')
        variant_params = {}
    else:
        ckpt_path = os.path.join(_RUN_DIR, subdir_raw, data_name, label, 'checkpoint', 'CTD_Mamba_best.pth')
        variant_params = parse_variant_params(label, base_config)

    # Architecture params
    T = variant_params.get('diffusion_steps', base_config.diffusion_steps)
    mamba_layers = variant_params.get('mamba_num_layers', base_config.mamba_num_layers)
    se_red = variant_params.get('se_reduction', base_config.se_reduction)

    # Load state_dict to detect VAE dims
    state_dict = torch.load(ckpt_path, map_location='cpu')
    vae_keys = [k for k in state_dict.keys() if k.startswith('condition_vae')]
    if label == 'main' and any('input_proj' in k for k in vae_keys):
        ckpt_hidden = state_dict['condition_vae.input_proj.0.weight'].shape[0]
        ckpt_latent = state_dict['condition_vae.mu_layer.weight'].shape[0]
    elif label == 'main':
        ckpt_hidden = base_config.vae_hidden_dim
        ckpt_latent = base_config.vae_latent_dim
    else:
        ckpt_hidden = 128
        ckpt_latent = 32

    print(f'[CKPT] {label}: T={T}, mamba_layers={mamba_layers}, se_reduction={se_red}')
    print(f'[CKPT] vae_hidden_dim={ckpt_hidden}, vae_latent_dim={ckpt_latent}')

    # Build opt
    class DynOpt:
        def __init__(self, base, T, ml, sr, vae_hd, vae_ld):
            self.condition_vae_ckpt = ""
            self.feature_mode = getattr(base, 'feature_mode', 'M')
            self.condition_dim = getattr(base, 'condition_dim', 6)
            self.embedding_dim = getattr(base, 'embedding_dim', 128)
            self.data_dim = getattr(base, 'data_dim', 1)
            self.seq_len = getattr(base, 'seq_len', 96)
            self.diffusion_steps = T
            self.mamba_dim = getattr(base, 'mamba_dim', 256)
            self.hidden_dim = getattr(base, 'hidden_dim', 256)
            self.mamba_num_layers = ml
            self.se_reduction = sr
            self.prediction_type = getattr(base, 'prediction_type', 'v')
            self.noise_schedule = getattr(base, 'noise_schedule', 'cosine')
            self.beta_min = float(getattr(base, 'beta_min', 0.0001))
            self.beta_max = float(getattr(base, 'beta_max', 0.02))
            self.cosine_s = float(getattr(base, 'cosine_s', 0.008))
            self.vae_latent_dim = vae_ld
            self.vae_hidden_dim = vae_hd

    opt = DynOpt(base_config, T, mamba_layers, se_red, ckpt_hidden, ckpt_latent)

    # Create model
    model = CTD_Mamba_Diff(opt, ori_data)

    # Handle VAE architecture
    if label != 'main':
        old_vae = OldSeqConditionCVAE(
            condition_dim=opt.condition_dim,
            latent_dim=opt.vae_latent_dim,
            hidden_dim=opt.vae_hidden_dim,
        )
        model.condition_vae = old_vae
        model.vae_loaded = True
    else:
        model.vae_loaded = True
        model.condition_vae.eval()
        if hasattr(model, 'direct_cond_proj'):
            del model.direct_cond_proj

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f'[LOAD] Missing: {len(missing)}, Unexpected: {len(unexpected)}')
    model.to(model.device)
    model.eval()

    # Generate (4x for ETT/AirQuality, 1x for FD001)
    generate_times = 4 if data_name in ['etth1', 'etth2', 'AirQuality(bj)', 'AirQuality(Italian)'] else 1
    condition_tensor_dev = condition_tensor.to(model.device)
    synthetic_list = []

    for i in range(generate_times):
        print(f'[GEN] Batch {i+1}/{generate_times}...')
        with torch.no_grad():
            batch = model.generation_ddim(
                num_samples=ori_data.shape[0],
                conditions=condition_tensor_dev,
                eta=0.0,
                kl_correction=False,
            )
        synthetic_list.append(batch)

    synthetic_data = torch.cat(synthetic_list, axis=0).cpu().numpy()

    # Stats
    real_f, fake_f = ori_data.reshape(-1), synthetic_data.reshape(-1)
    print(f'[STATS] Real: mean={real_f.mean():.6f}, std={real_f.std():.6f}')
    print(f'[STATS] Gen:  mean={fake_f.mean():.6f}, std={fake_f.std():.6f}')
    print(f'[STATS] Std ratio: {fake_f.std() / real_f.std():.4f}')

    # Save
    save_path = os.path.join(save_dir_root, f'{data_name}.npy')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, synthetic_data)
    print(f'[SAVED] {save_path}, shape: {synthetic_data.shape}')

    del model, state_dict
    torch.cuda.empty_cache()

if __name__ == '__main__':
    datasets = sys.argv[1:] if len(sys.argv) > 1 else ['etth1', 'etth2', 'AirQuality(bj)', 'AirQuality(Italian)', 'FD001']
    save_root = os.path.join(_RUN_DIR, 'output')
    for ds in datasets:
        generate_for_dataset(ds, save_root)
    print('\n========== All datasets generated! ==========')
