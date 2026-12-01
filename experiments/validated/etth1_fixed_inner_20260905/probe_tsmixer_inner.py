"""Read-only CPU probe of initial TSMixer inner trajectory, same Adam formula."""
import configparser
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from TSlib.models.TSMixer import Model
from TSlib.lib.dataloader import real_data_loading, load_scaler
from run_sample2_meta7 import MetaCondOptSampler

torch.set_num_threads(1)
torch.manual_seed(0)
out = Path(__file__).resolve().parent
s = MetaCondOptSampler.__new__(MetaCondOptSampler)
s.dataset_name = 'etth1'
s.device = torch.device('cpu')
s.inner_beta1, s.inner_beta2, s.inner_eps = .9, .999, 1e-8
cfg = configparser.ConfigParser()
cfg.read(ROOT / 'configs/etth1/TSMixer.conf', encoding='utf-8')
model = Model(s._build_args(cfg, 'TSMixer')).train()
model.load_state_dict(torch.load(
    ROOT / 'outputmeta6_try/evaluator_models/etth1/base/rand_init_TSMixer.pth',
    map_location='cpu')[0])
_, val, _, real = real_data_loading('etth1', 'S')
generated = np.load(out / 'etth1/TSMixer/cond_opt_gen_epoch_1.npy')
x = torch.tensor(np.concatenate([real, generated]), dtype=torch.float32)
v = torch.tensor(val, dtype=torch.float32)
mn, mx = load_scaler('etth1')
scale = torch.tensor(np.asarray(mx) - np.asarray(mn), dtype=torch.float32)
params = list(model.parameters())
moments = [torch.zeros_like(p) for p in params]
variances = [torch.zeros_like(p) for p in params]
shuffle = torch.Generator().manual_seed(0)
t = 0
rows = []
batch_rows = []
for epoch in range(1, 321):
    order = torch.randperm(len(x), generator=shuffle)
    train_total = 0
    for start in range(0, len(x), 32):
        batch = x[order[start:start + 32]]
        pred = model(batch[:, :96], None, batch[:, 96:], None)
        loss = torch.nn.functional.mse_loss(pred, batch[:, 96:])
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        t += 1
        with torch.no_grad():
            for i, (p, g) in enumerate(zip(params, grads)):
                if g is not None:
                    moments[i], variances[i], step = s._adam_step(g, moments[i], variances[i], t)
                    p.add_(step, alpha=-.001)
        train_total += loss.item() * len(batch)
        if 295 <= epoch <= 305:
            with torch.no_grad():
                batch_u = ((model(v[:, :96], None, v[:, 96:], None)
                            - v[:, 96:]) * scale).abs().mean().item()
            batch_rows.append([epoch, start // 32 + 1, len(batch), loss.item(), batch_u])
    with torch.no_grad():
        pred = model(v[:, :96], None, v[:, 96:], None)
        u = ((pred - v[:, 96:]) * scale).abs().mean().item()
    rows.append([epoch, train_total / len(x), u])
    if epoch in (228, 280, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 310, 320):
        print(rows[-1], flush=True)
with (out / 'tsmixer_initial_inner_trajectory.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['inner_epoch', 'train_mse', 'val_mae'])
    writer.writerows(rows)
with (out / 'tsmixer_initial_inner_batches.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['inner_epoch', 'batch', 'batch_size', 'batch_train_mse', 'val_mae_after_update'])
    writer.writerows(batch_rows)
