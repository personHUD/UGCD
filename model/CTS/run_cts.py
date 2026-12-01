# -*- coding: utf-8 -*-
"""Generate GenDataCode windows with the CTS procedure.

Stages: VAE representation -> condition clustering -> DCS/NNS selection ->
decision-tree condition-to-latent mapping -> latent sampling and decoding.
"""
from __future__ import annotations
import argparse, os, random, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
DICO_DIR = os.path.join(ROOT, 'model', 'DiCo-Mamba')
for _p in (ROOT, DICO_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from TSlib.lib.dataloader import real_data_loading, full_real_data_loading
from lib.condition import build_conditions
from model.CTS.cts import CTSGenerator

TIMES = {'downstream': {'etth1': 8, 'etth2': 16, 'AirQuality(Italian)': 8, 'FD001': 1},
         'quality': {'etth1': 8, 'etth2': 8, 'AirQuality(Italian)': 8, 'FD001': 2}}
FEATURE = {'etth1': 'S', 'etth2': 'S', 'AirQuality(Italian)': 'M', 'FD001': 'MS'}

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def load_data(name, feature):
    _, _, _, train_g = real_data_loading(name, feature)
    _, _, _, full_g, _, _ = full_real_data_loading(name)
    c = build_conditions(name, ori_data=full_g)
    if os.environ.get('TRAIN_DATA_G_HALF') == '1':
        # 与 TSlib 半量门同源子集 (种子 2026): CTS 可见条件与其余生成器严格一致
        idx = np.sort(np.random.RandomState(2026).choice(len(c), len(train_g),
                                                         replace=len(c) < len(train_g)))
        c = c[idx]
    elif len(c) != len(train_g):
        rng = np.random.RandomState(3407)
        idx = rng.choice(len(c), len(train_g), replace=len(c) < len(train_g))
        c = c[idx]
    return np.asarray(train_g, np.float32), np.asarray(c, np.float32)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=list(FEATURE))
    p.add_argument('--feature', default=None)
    p.add_argument('--protocol', choices=['downstream', 'quality'], default='downstream')
    p.add_argument('--generate-times', type=int, default=None)
    p.add_argument('--latent-dim', type=int, default=32)
    p.add_argument('--hidden-dim', type=int, default=256)
    p.add_argument('--n-clusters', type=int, default=5)
    p.add_argument('--k1', type=int, default=2); p.add_argument('--k2', type=int, default=8)
    p.add_argument('--vae-epochs', type=int, default=200); p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--beta', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=3407); p.add_argument('--device', default=None); p.add_argument('--out')
    p.add_argument('--checkpoint', default=None, help='reuse a previously trained CTS checkpoint')
    p.add_argument('--skip-train', action='store_true', help='sample from --checkpoint without refitting')
    a = p.parse_args(); seed_all(a.seed)
    times = a.generate_times if a.generate_times is not None else TIMES[a.protocol][a.dataset]
    x, c = load_data(a.dataset, a.feature or FEATURE[a.dataset])
    if c.ndim == 3: c = c.mean(1)
    if a.skip_train and not a.checkpoint:
        p.error('--skip-train requires --checkpoint')
    state = None
    if a.checkpoint:
        state = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
        if (state['seq_len'], state['channels']) != (x.shape[1], x.shape[2]):
            raise ValueError('checkpoint window shape differs from loaded data')
        a.latent_dim = int(state['latent_dim'])
    model = CTSGenerator(x.shape[1], x.shape[2], a.latent_dim, a.hidden_dim,
                         a.n_clusters, a.k1, a.k2, a.device)
    if a.skip_train:
        model.vae.load_state_dict(state['vae']); model.vae.eval()
        model.x, model.conditions = x, np.asarray(state['conditions'], np.float32)
        model.mu, model.logvar = np.asarray(state['mu']), np.asarray(state['logvar'])
        model.labels, model.centers = np.asarray(state['labels']), np.asarray(state['centers'])
        if len(model.conditions) != len(x) or not np.allclose(model.conditions, c):
            raise ValueError('checkpoint conditions differ from current training windows')
        print(f'[CTS] reused checkpoint {a.checkpoint}')
    else:
        print(f'[CTS] fit VAE x={x.shape}, conditions={c.shape}, epochs={a.vae_epochs}')
        model.fit_vae(x, a.vae_epochs, a.batch_size, a.lr, a.beta, a.seed)
        model.fit_conditions(c, a.seed)
    target = np.tile(c, (times, 1)); anchors = np.tile(np.arange(len(c)), times)
    y = model.generate(target, anchors=anchors, seed=a.seed + 1)
    out = a.out or os.path.join(HERE, 'output', a.dataset, f'cts_{a.protocol}.npy')
    os.makedirs(os.path.dirname(out), exist_ok=True); np.save(out, y)
    torch.save({'vae': model.vae.state_dict(), 'seq_len': x.shape[1], 'channels': x.shape[2],
                'latent_dim': a.latent_dim, 'conditions': c, 'mu': model.mu,
                'logvar': model.logvar, 'labels': model.labels, 'centers': model.centers},
               os.path.splitext(out)[0] + '.pt')
    print(f'protocol={a.protocol}, generate_times={times}')
    print(f'saved {out} shape={y.shape}')

if __name__ == '__main__': main()
