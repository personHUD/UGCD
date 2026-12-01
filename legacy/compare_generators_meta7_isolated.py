"""Evaluate RealOnly, three existing generators, and per-model Meta7 data."""

import argparse
import csv
import os
import traceback
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.meta7.engine import (MetaCondOptSampler, _build_model_standalone,
                              _evaluate_model, _train_one_model, set_seed)
from TSlib.lib.dataloader import real_data_loading


METHODS = ['RealOnly', 'TimeGAN', 'TimeVAE', 'Diffusion-TS',
           'CTD_Mamba_Diff', 'Meta7']


def load_array(path):
    x = np.load(path, allow_pickle=True)
    if x.ndim != 3 or not np.issubdtype(x.dtype, np.number):
        raise ValueError(f'invalid generated array: shape={x.shape}, dtype={x.dtype}')
    x = x.astype(np.float32, copy=False)
    if not np.isfinite(x).all():
        raise ValueError('generated data contains NaN/Inf')
    return x


def generated_path(method, dataset):
    output = ROOT / 'model' / method / 'output'
    candidates = (output / dataset / f'{dataset}.npy', output / f'{dataset}.npy')
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--pipeline-root', required=True)
    p.add_argument('--seed', type=int, default=3407)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    a = p.parse_args()
    out = Path(a.pipeline_root)
    result_dir = out / a.dataset / 'comparison' / a.model
    model_dir = result_dir / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    sampler = MetaCondOptSampler.__new__(MetaCondOptSampler)
    sampler.dataset_name = a.dataset
    sampler.device = device
    sampler._X_original_np = None
    cfg = sampler._load_config(a.model)
    args = sampler._build_args(cfg, a.model)
    args.use_gpu = device.type == 'cuda'
    train, _, test, _ = real_data_loading(a.dataset,
        cfg.get('data', 'feature_mode', fallback='MS'))
    meta_path = out / 'meta7' / a.dataset / a.model / 'cond_opt_gen.npy'
    meta = load_array(meta_path)
    n_meta = len(meta)
    rows = []
    for method in a.methods:
        row = {'dataset': a.dataset, 'downstream_model': a.model,
               'generation_method': method, 'seed': a.seed,
               'status': 'RUNNING', 'n_real': len(train), 'n_gen': 0,
               'generated_file': '', 'error': ''}
        try:
            if method == 'RealOnly':
                train_input = train
            else:
                path = (meta_path if method == 'Meta7' else
                        generated_path(method, a.dataset))
                generated = load_array(path)
                if tuple(generated.shape[1:]) != tuple(train.shape[1:]):
                    raise ValueError(f'shape mismatch: {generated.shape} vs {train.shape}')
                if len(generated) < n_meta:
                    raise ValueError(f'only {len(generated)} samples; Meta7 has {n_meta}')
                generated = generated[:n_meta]
                train_input = np.concatenate([train, generated], axis=0)
                row.update(n_gen=len(generated), generated_file=str(path))
            set_seed(a.seed)
            model = _build_model_standalone(args, a.model, device)
            model._meta7_single_target = a.dataset == 'FD001'
            loss = _train_one_model(model, train_input, args.seq_len,
                                    args.pred_len, device, nn.MSELoss(), args)
            mae, rmse, mape, _ = _evaluate_model(
                model, test, args.seq_len, args.pred_len, device, args, a.dataset)
            checkpoint = model_dir / f'{method}.pth'
            torch.save(model.state_dict(), checkpoint)
            row.update(status='OK', seq_len=args.seq_len, pred_len=args.pred_len,
                       train_loss=float(loss), test_mae=float(mae),
                       test_rmse=float(rmse), test_mape=float(mape),
                       model_file=str(checkpoint))
        except Exception as exc:
            traceback.print_exc()
            row.update(status='FAILED', error=f'{type(exc).__name__}: {exc}')
        row['finished_at'] = datetime.now().isoformat(timespec='seconds')
        rows.append(row)
        with (result_dir / 'results.csv').open('w', newline='', encoding='utf-8-sig') as f:
            fields = sorted({k for r in rows for k in r})
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
