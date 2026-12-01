# -*- coding: utf-8 -*-
"""Evaluate ALL available checkpoints for each dataset"""
from __future__ import absolute_import, division, print_function
import warnings; warnings.filterwarnings("ignore")
import os, sys, re, torch, numpy as np, random
from scipy.stats import wasserstein_distance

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
    """Parse architecture params from variant name like ctd_m4_d1000_s8"""
    params = {}
    m = re.search(r'm(\d+)', variant_name)
    params['mamba_num_layers'] = int(m.group(1)) if m else base_opt.mamba_num_layers

    d = re.search(r'd(\d+)', variant_name)
    params['diffusion_steps'] = int(d.group(1)) if d else base_opt.diffusion_steps

    s = re.search(r's(\d+)', variant_name)
    params['se_reduction'] = int(s.group(1)) if s else base_opt.se_reduction

    return params

def get_all_checkpoints(data_name):
    """Return list of (checkpoint_path, label) for this dataset"""
    ckpts = []
    sens_base = os.path.join(_RUN_DIR, 'sensitivity_results', data_name)
    if os.path.exists(sens_base):
        for variant in sorted(os.listdir(sens_base)):
            ckpt = os.path.join(sens_base, variant, 'checkpoint', 'CTD_Mamba_best.pth')
            if os.path.exists(ckpt):
                ckpts.append((ckpt, variant))
    # main checkpoint
    main_ckpt = os.path.join(_PROJECT_DIR, 'output', data_name, 'checkpoint', 'CTD_Mamba_best.pth')
    if os.path.exists(main_ckpt):
        # Avoid duplicate if sensitivity has a matching one
        if not any(c[0] == main_ckpt for c in ckpts):
            ckpts.append((main_ckpt, 'main'))
    return ckpts

def main():
    data_name = sys.argv[1] if len(sys.argv) > 1 else 'etth1'
    print(f'\n========== Evaluating all checkpoints for {data_name} ==========')
    random.seed(3407); np.random.seed(3407); torch.manual_seed(3407)

    # Load base config
    cfg_map = {'etth1': 'etth1.conf', 'etth2': 'etth2.conf',
               'AirQuality(bj)': 'AirQuality(bj).conf',
               'AirQuality(Italian)': 'AirQuality(Italian).conf',
               'FD001': 'C-MAPSS.conf'}
    base_config = ConfigLoader(os.path.join(_RUN_DIR, 'config', cfg_map[data_name]))

    # Load real data (use feature_mode from config)
    feature_mode = getattr(base_config, 'feature_mode', 'M')
    print(f'[DATA] Using feature_mode={feature_mode}')
    train_data, val_data, test_data, train_data_g = real_data_loading(data_name, feature_mode)
    ori_data = train_data_g

    _, _, _, train_data_g_full, _, _ = full_real_data_loading(data_name)
    conditions = build_conditions(data_name, ori_data=train_data_g_full)
    condition_tensor = torch.tensor(conditions, dtype=torch.float32)
    if condition_tensor.shape[0] != ori_data.shape[0]:
        idx = np.random.choice(condition_tensor.shape[0], ori_data.shape[0], replace=True)
        condition_tensor = condition_tensor[idx]

    print(f'[DATA] Real shape: {ori_data.shape}, std={ori_data.std():.6f}')
    print(f'[DATA] Condition shape: {condition_tensor.shape}')

    ckpts = get_all_checkpoints(data_name)
    print(f'[INFO] Found {len(ckpts)} checkpoints')

    results = []

    for ckpt_path, label in ckpts:
        print(f'\n--- {label} ---')
        print(f'    {ckpt_path}')

        # Load checkpoint state dict first (need to inspect VAE architecture)
        state_dict = torch.load(ckpt_path, map_location='cpu')

        # Parse variant-specific params
        variant_params = {}
        if label != 'main':
            variant_params = parse_variant_params(label, base_config)
        else:
            # main checkpoint uses whatever the config says
            pass

        # Determine architecture params
        T = variant_params.get('diffusion_steps', base_config.diffusion_steps)
        mamba_layers = variant_params.get('mamba_num_layers', base_config.mamba_num_layers)
        se_red = variant_params.get('se_reduction', base_config.se_reduction)

        # Determine VAE dims from checkpoint state_dict
        vae_keys = [k for k in state_dict.keys() if k.startswith('condition_vae')]
        if label == 'main' and any('input_proj' in k for k in vae_keys):
            # CNN-based SeqConditionCVAE: detect dims from state_dict shapes
            ckpt_hidden = state_dict['condition_vae.input_proj.0.weight'].shape[0]
            ckpt_latent = state_dict['condition_vae.mu_layer.weight'].shape[0]
        elif label == 'main':
            # Fallback to config dims
            ckpt_hidden = base_config.vae_hidden_dim
            ckpt_latent = base_config.vae_latent_dim
        else:
            # OldSeqConditionCVAE (MLP) — fixed dims for sensitivity checkpoints
            ckpt_hidden = 128
            ckpt_latent = 32

        print(f'    T={T}, mamba_layers={mamba_layers}, se_reduction={se_red}')
        print(f'    vae_hidden_dim={ckpt_hidden}, vae_latent_dim={ckpt_latent}')

        # Build option object matching checkpoint architecture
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

        # Handle VAE architecture differences
        if label != 'main':
            # Sensitivity checkpoints: trained with OldSeqConditionCVAE (MLP, dims=32/128)
            old_vae = OldSeqConditionCVAE(
                condition_dim=opt.condition_dim,
                latent_dim=opt.vae_latent_dim,
                hidden_dim=opt.vae_hidden_dim,
            )
            model.condition_vae = old_vae
            model.vae_loaded = True
        else:
            # Main checkpoint: trained with SeqConditionCVAE (CNN-based).
            # VAE weights come from checkpoint state_dict, but vae_loaded=False
            # (no pre-trained VAE was loaded at init). Set vae_loaded=True so
            # forward() uses VAE encode path.
            model.vae_loaded = True
            model.condition_vae.eval()
            # Remove direct_cond_proj if created during init (no longer needed)
            if hasattr(model, 'direct_cond_proj'):
                del model.direct_cond_proj

        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f'    Missing: {len(missing)}, Unexpected: {len(unexpected)}')
        # Print important missing keys (not buffer differences)
        important_missing = [k for k in missing if 'betas' not in k and 'alphas' not in k
                            and 'posterior' not in k and 'sqrt' not in k]
        if important_missing:
            print(f'    Important missing: {important_missing[:5]}')

        model.to(model.device)
        model.eval()

        # Generate
        condition_tensor_dev = condition_tensor.to(model.device)
        with torch.no_grad():
            gen = model.generation_ddim(
                num_samples=ori_data.shape[0],
                conditions=condition_tensor_dev,
                eta=0.0,
                kl_correction=False,
            )
        gen_np = gen.cpu().numpy()

        # Evaluate
        real_flat = ori_data.reshape(-1)
        gen_flat = gen_np.reshape(-1)
        w_dist = wasserstein_distance(real_flat, gen_flat)
        std_ratio = float(gen_np.std() / ori_data.std())

        print(f'    std_real={ori_data.std():.6f}, std_gen={gen_np.std():.6f}')
        print(f'    std_ratio={std_ratio:.4f}, Wasserstein={w_dist:.6f}')
        results.append((label, std_ratio, w_dist, T, mamba_layers, se_red))

        # Cleanup
        del model, state_dict
        torch.cuda.empty_cache()

    # Rankings
    print(f'\n{"="*70}')
    print(f'Ranked by |std_ratio - 1.0| (lower is better)')
    print(f'{"="*70}')
    ranked_std = sorted(results, key=lambda x: abs(x[1] - 1.0))
    for i, (label, sr, w, T, ml, sr_red) in enumerate(ranked_std):
        print(f'  {i+1}. {label:30s} sr={sr:.4f} | W={w:.6f} | T={T}, m={ml}, s={sr_red}')

    print(f'\n{"="*70}')
    print(f'Ranked by Wasserstein (lower is better)')
    print(f'{"="*70}')
    ranked_w = sorted(results, key=lambda x: x[2])
    for i, (label, sr, w, T, ml, sr_red) in enumerate(ranked_w):
        print(f'  {i+1}. {label:30s} W={w:.6f} | sr={sr:.4f} | T={T}, m={ml}, s={sr_red}')

if __name__ == '__main__':
    main()
