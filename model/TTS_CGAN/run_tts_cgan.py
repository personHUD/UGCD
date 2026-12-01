"""Train/sample TTS-CGAN and write GenDataCode-compatible ``.npy`` output.

Examples (run from the GenDataCode directory)::

    python model/TTS_CGAN/run_tts_cgan.py etth1 --epochs 200 --generate-times 8
    python model/TTS_CGAN/run_tts_cgan.py FD001 --feature MS --epochs 300
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from TSlib.lib.dataloader import real_data_loading
from model.TTS_CGAN import TTSGenerator, TTSDiscriminator


FEATURES = {'etth1': 'S', 'etth2': 'S', 'AirQuality(bj)': 'M',
            'AirQuality(Italian)': 'M', 'FD001': 'MS', 'FD002': 'MS',
            'FD001_seq64': 'MS'}

# 与其他生成基线一致：生成倍数只影响输出数量，不改变窗口和特征处理。
DOWNSTREAM_TIMES = {'etth1': 8, 'etth2': 16, 'AirQuality(Italian)': 8,
                    'AirQuality(bj)': 8, 'FD001': 1, 'FD002': 1,
                    'FD001_seq64': 1}
QUALITY_TIMES = {'etth1': 8, 'etth2': 8, 'AirQuality(Italian)': 8,
                 'AirQuality(bj)': 8, 'FD001': 2, 'FD002': 2,
                 'FD001_seq64': 2}


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def make_labels(x: np.ndarray, n_classes: int) -> np.ndarray:
    """Stable pseudo classes for datasets without explicit class labels."""
    score = x.mean(axis=(1, 2))
    edges = np.quantile(score, np.linspace(0, 1, n_classes + 1)[1:-1])
    return np.digitize(score, edges).astype(np.int64)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', choices=sorted(FEATURES))
    p.add_argument('--feature', default=None, choices=['S', 'M', 'MS'])
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--protocol', choices=['downstream', 'quality'], default='downstream',
                   help='生成协议；与主表 downstream 或质量表 quality 对齐')
    p.add_argument('--generate-times', type=int, default=None,
                   help='覆盖协议中的生成倍数')
    p.add_argument('--latent-dim', type=int, default=128)
    p.add_argument('--num-classes', type=int, default=5)
    p.add_argument('--embed-dim', type=int, default=64)
    p.add_argument('--depth', type=int, default=3)
    p.add_argument('--lr-g', type=float, default=2e-4)
    p.add_argument('--lr-d', type=float, default=2e-4)
    p.add_argument('--seed', type=int, default=3407)
    p.add_argument('--device', default=None, help='cuda, cpu, or auto (default)')
    p.add_argument('--out', default=None, help='output .npy path')
    p.add_argument('--checkpoint', default=None, help='optional generator checkpoint')
    p.add_argument('--skip-train', action='store_true', help='sample a checkpoint')
    args = p.parse_args(argv)
    seed_all(args.seed)
    feature = args.feature or FEATURES[args.dataset]
    protocol_times = QUALITY_TIMES if args.protocol == 'quality' else DOWNSTREAM_TIMES
    generate_times = args.generate_times if args.generate_times is not None else protocol_times[args.dataset]
    train, _, _, train_g = real_data_loading(args.dataset, feature)
    x = np.asarray(train_g, dtype=np.float32)
    if x.ndim != 3 or len(x) == 0:
        raise ValueError(f'expected non-empty [N,L,F] training windows, got {x.shape}')
    labels = make_labels(x, args.num_classes)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    g = TTSGenerator(x.shape[1], x.shape[2], args.num_classes, args.latent_dim,
                     args.embed_dim, args.depth).to(device)
    d = TTSDiscriminator(x.shape[1], x.shape[2], args.num_classes,
                         args.embed_dim, args.depth).to(device)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device)
        g.load_state_dict(state.get('generator', state))
    if not args.skip_train:
        loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(labels)),
                            batch_size=args.batch_size, shuffle=True, drop_last=False)
        go = torch.optim.Adam(g.parameters(), args.lr_g, betas=(0.0, 0.9))
        do = torch.optim.Adam(d.parameters(), args.lr_d, betas=(0.0, 0.9))
        ce = torch.nn.CrossEntropyLoss()
        for epoch in range(args.epochs):
            for real, y in loader:
                real, y = real.to(device), y.to(device)
                z = torch.randn(len(real), args.latent_dim, device=device)
                fake = g(z, torch.randint(args.num_classes, (len(real),), device=device)).detach()
                ra, rc = d(real); fa, _ = d(fake)
                dl = torch.nn.functional.softplus(-ra).mean() + torch.nn.functional.softplus(fa).mean() + ce(rc, y)
                do.zero_grad(); dl.backward(); do.step()
                z = torch.randn(len(real), args.latent_dim, device=device)
                fake_y = torch.randint(args.num_classes, (len(real),), device=device)
                ga, gc = d(g(z, fake_y))
                gl = torch.nn.functional.softplus(-ga).mean() + ce(gc, fake_y)
                go.zero_grad(); gl.backward(); go.step()
            if (epoch + 1) % max(1, args.epochs // 10) == 0:
                print(f'epoch={epoch + 1}/{args.epochs} d={dl.item():.4f} g={gl.item():.4f}')
    g.eval(); generated = []
    with torch.no_grad():
        for _ in range(generate_times):
            y = torch.from_numpy(labels)
            for batch in DataLoader(y, batch_size=args.batch_size):
                z = torch.randn(len(batch), args.latent_dim, device=device)
                generated.append(g(z, batch.to(device)).cpu().numpy())
    generated = np.concatenate(generated, axis=0).astype(np.float32)
    default_name = f'tts_cgan_{args.protocol}.npy'
    out = Path(args.out) if args.out else HERE / 'output' / args.dataset / default_name
    out.parent.mkdir(parents=True, exist_ok=True); np.save(out, generated)
    ckpt = out.parent / 'checkpoint.pt'
    torch.save({'generator': g.state_dict(), 'seq_len': x.shape[1], 'channels': x.shape[2],
                'num_classes': args.num_classes, 'latent_dim': args.latent_dim}, ckpt)
    print(f'protocol={args.protocol}, generate_times={generate_times}')
    print(f'saved {out} shape={generated.shape}')
    print(f'saved {ckpt}')


if __name__ == '__main__':
    main()
