"""Compare Meta7 fixed-budget outer loss histories with historical Meta6 logs."""
import csv
import json
from pathlib import Path
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
MODELS = ['RLinear', 'TSMixer', 'PatchTST', 'LSTM', 'Informer']


def read_history(path):
    text = path.read_text(encoding='utf-8', errors='replace') if path.exists() else ''
    matches = re.findall(r'\[Meta\] Epoch (\d+)/\d+: U=([\d.e+\-]+)', text)
    values = np.array([float(value) for _, value in matches])
    budgets = [int(x) for x in re.findall(r'\[InnerFixed\] \w+: epochs=(\d+)', text)]
    gradients = re.findall(r'\[OuterGrad\] mu=([\d.e+\-]+) log_sigma=([\d.e+\-]+)', text)
    return values, budgets, np.array(gradients, dtype=float)


def stats(values):
    if not len(values):
        return {'epochs': 0}
    delta = np.diff(values)
    return dict(epochs=len(values), first=float(values[0]), last=float(values[-1]),
                best=float(values.min()), best_epoch=int(values.argmin()) + 1,
                reduction_percent=float((values[0] - values[-1]) / abs(values[0]) * 100),
                last20_mean=float(values[-20:].mean()), last20_std=float(values[-20:].std()),
                max_abs_jump=float(np.max(np.abs(delta))) if len(delta) else 0,
                decrease_fraction=float(np.mean(delta < 0)) if len(delta) else 0)


summary = {}
fig, axes = plt.subplots(5, 2, figsize=(13, 17))
for row, name in enumerate(MODELS):
    old, _, _ = read_history(ROOT / 'outputmeta6_try' / 'logs' / f'02_meta6_etth1_{name}.log')
    new, budgets, gradients = read_history(OUT / 'logs' / f'{name}.log')
    summary[name] = {'old': stats(old), 'new': stats(new), 'inner_epochs': sorted(set(budgets))}
    if len(gradients):
        summary[name]['gradients'] = dict(mu_min=float(gradients[:, 0].min()),
                                        mu_max=float(gradients[:, 0].max()),
                                        log_sigma_min=float(gradients[:, 1].min()),
                                        log_sigma_max=float(gradients[:, 1].max()))
    left, right = axes[row]
    for values, label, color in [(old, 'Meta6 (historical)', '#9ca3af'),
                                  (new, 'Meta7 (fixed length)', '#2364aa')]:
        if len(values):
            left.plot(np.arange(1, len(values) + 1), values, label=label, color=color, lw=1.4)
    left.set_title(name + ': old vs new');left.set_ylabel('Validation MAE, original scale')
    left.legend(fontsize=8)
    if len(new):
        right.plot(np.arange(1, len(new) + 1), new, color='#2364aa', lw=1.4)
    right.set_title(f'{name}: Meta7 only (inner K={sorted(set(budgets))})')
    right.set_ylabel('Validation MAE, original scale')
    for ax in (left, right):
        ax.set_xlabel('Outer epoch');ax.grid(alpha=.2)
fig.suptitle('ETTh1: fixed inner training length and replayed inner RNG\n'
             'Learning rates unchanged; historical comparison is not a controlled rerun', fontsize=13)
fig.tight_layout(rect=(0, 0, 1, .96))
fig.savefig(OUT / 'loss_comparison.png', dpi=160)
plt.close(fig)
(OUT / 'loss_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
with (OUT / 'loss_summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=['model', 'version', *stats(np.array([1., 1.])).keys()])
    writer.writeheader()
    for name, result in summary.items():
        for version in ('old', 'new'):
            writer.writerow(dict(model=name, version=version, **result[version]))
print(json.dumps(summary, indent=2))
