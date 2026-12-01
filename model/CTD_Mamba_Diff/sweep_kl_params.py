# -*- coding: utf-8 -*-
"""KL correction parameter sweep for AirQuality(Italian) — evaluate Wasserstein, std ratio, ACF"""
from __future__ import absolute_import, division, print_function
import warnings; warnings.filterwarnings("ignore")
import os, sys, time, json
_RUN_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_RUN_DIR))
if _PROJECT_DIR not in sys.path: sys.path.insert(0, _PROJECT_DIR)
if _RUN_DIR not in sys.path: sys.path.insert(0, _RUN_DIR)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch, numpy as np
from scipy.stats import wasserstein_distance, pearsonr
from lib.config_loader import ConfigLoader
from lib.condition import build_conditions
from TSlib.lib.dataloader import real_data_loading, full_real_data_loading
from modules.model import CTD_Mamba_Diff

data_name = 'AirQuality(Italian)'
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

print(f"[INFO] Real data: shape={ori_data.shape}, mean={ori_data.mean():.6f}, std={ori_data.std():.6f}")

model = CTD_Mamba_Diff(opt, ori_data)
ckpt = os.path.join(_PROJECT_DIR, 'output', data_name, 'checkpoint', "CTD_Mamba_best.pth")
model.load_state_dict(torch.load(ckpt, map_location=model.device), strict=False)
condition_tensor = condition_tensor.to(model.device)

real_flat = ori_data.reshape(-1)

def multi_lag_acf(seq, lags):
    vals = []
    for lag in lags:
        if lag >= len(seq): continue
        r = pearsonr(seq[lag:], seq[:-lag])[0] or 0
        vals.append(r)
    return np.mean(vals)

def evaluate(gen_data):
    """Evaluate generation quality: Wasserstein, std ratio, ACF diff"""
    gen_flat = gen_data.reshape(-1)
    w_dist = wasserstein_distance(real_flat, gen_flat)
    std_ratio = gen_data.std() / ori_data.std()
    mean_diff = abs(gen_data.mean() - ori_data.mean())

    n_lags = [1, 2, 4, 8, 16]
    n_sample = min(100, ori_data.shape[0])
    indices = np.random.choice(ori_data.shape[0], n_sample, replace=False)
    ac_diffs = []
    for idx in indices:
        real_seq = ori_data[idx, :, 0]
        fake_seq = gen_data[idx, :, 0]
        r_ac = multi_lag_acf(real_seq, n_lags)
        f_ac = multi_lag_acf(fake_seq, n_lags)
        ac_diffs.append(abs(r_ac - f_ac))
    ac_diff = float(np.mean(ac_diffs))

    # Composite score: lower is better
    # Wasserstein < 0.015, std_ratio in [0.95, 1.05], ac_diff < 0.08
    score = 0
    if w_dist < 0.015: score += 1
    if 0.95 <= std_ratio <= 1.05: score += 1
    if mean_diff < 0.01: score += 1
    if ac_diff < 0.08: score += 1

    return {
        'w_dist': w_dist,
        'std_ratio': std_ratio,
        'mean_diff': mean_diff,
        'ac_diff': ac_diff,
        'score': score,
        'gen_mean': float(gen_data.mean()),
        'gen_std': float(gen_data.std()),
    }

# KL sweep grid
kl_scales = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
kl_last_stepss = [5, 10, 20, 50, 100, 200]

results = []
n_gen = ori_data.shape[0]  # 81 samples

for kl_scale in kl_scales:
    for kl_last_steps in kl_last_stepss:
        print(f"\n[SWEEP] kl_scale={kl_scale:.2f}, kl_last_steps={kl_last_steps}", end=' ')
        t0 = time.time()
        with torch.no_grad():
            batch = model.generation_ddim(
                num_samples=n_gen, conditions=condition_tensor,
                ddim_steps=None, eta=0.0,
                kl_correction=True, kl_last_steps=kl_last_steps, kl_scale=kl_scale,
            )
        elapsed = time.time() - t0

        gen_np = batch.numpy()
        metrics = evaluate(gen_np)
        metrics['kl_scale'] = kl_scale
        metrics['kl_last_steps'] = kl_last_steps
        metrics['time'] = f'{elapsed:.1f}s'
        results.append(metrics)
        print(f"| W={metrics['w_dist']:.6f} | std_r={metrics['std_ratio']:.4f} | ACF={metrics['ac_diff']:.4f} | score={metrics['score']}/4 | {elapsed:.1f}s")

print("\n\n" + "="*90)
print("KL SWEEP RESULTS (sorted by composite score, then Wasserstein)")
print("="*90)
results.sort(key=lambda r: (-r['score'], r['w_dist']))
print(f"{'kl_scale':>8} {'kl_last':>9} {'Wasserstein':>12} {'std_ratio':>10} {'mean_diff':>10} {'ACF_diff':>10} {'Score':>6} {'Time':>8}")
print("-"*90)
for r in results:
    print(f"{r['kl_scale']:>8.2f} {r['kl_last_steps']:>9d} {r['w_dist']:>12.6f} {r['std_ratio']:>10.4f} {r['mean_diff']:>10.6f} {r['ac_diff']:>10.4f} {r['score']:>6d} {r['time']:>8s}")

# Show best configs
print("\n\n=== BEST CONFIGS ===")
for r in results[:5]:
    print(f"  kl_scale={r['kl_scale']:.2f}, kl_last_steps={r['kl_last_steps']}, "
          f"score={r['score']}/4, W={r['w_dist']:.6f}, std_ratio={r['std_ratio']:.4f}, ACF={r['ac_diff']:.4f}")

# Save all results
out_dir = os.path.join(_RUN_DIR, 'output', data_name)
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, 'kl_sweep_results.json'), 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(f"\n[SAVED] Results to {os.path.join(out_dir, 'kl_sweep_results.json')}")

# Generate final best version
print("\n\n=== Generating final best version ===")
best = results[0]
print(f"Using kl_scale={best['kl_scale']:.2f}, kl_last_steps={best['kl_last_steps']}")
generate_times = getattr(opt, 'generate_times', 1)
synthetic_list = []
for i in range(generate_times):
    batch = model.generation_ddim(
        num_samples=n_gen, conditions=condition_tensor,
        ddim_steps=None, eta=0.0,
        kl_correction=True, kl_last_steps=best['kl_last_steps'], kl_scale=best['kl_scale'],
    )
    synthetic_list.append(batch)
synthetic_data = torch.cat(synthetic_list, axis=0).numpy()
save_path = os.path.join(out_dir, f'{data_name}_kl_opt.npy')
np.save(save_path, synthetic_data)
print(f"[SAVED] Best generation: {save_path}")
print(f"  shape={synthetic_data.shape}, mean={synthetic_data.mean():.6f}, std={synthetic_data.std():.6f}")
