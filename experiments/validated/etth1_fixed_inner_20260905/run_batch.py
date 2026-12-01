"""Run the five authorized ETTh1 Meta7 comparisons sequentially on one GPU."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
MODELS = ['RLinear', 'TSMixer', 'PatchTST', 'LSTM', 'Informer']
os.chdir(ROOT)
env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', LOKY_MAX_CPU_COUNT='8')
snapshot = OUT / 'source_snapshot'
snapshot.mkdir(exist_ok=True)
shutil.copy2(ROOT / 'run_sample2_meta7.py', snapshot / 'run_sample2_meta7.py')
for name in MODELS:
    shutil.copy2(ROOT / 'configs' / 'etth1' / f'{name}.conf', snapshot / f'{name}.conf')
status = []
for name in MODELS:
    command = [sys.executable, '-u', 'run_sample2_meta7.py', '--dataset', 'etth1',
               '--model_names', name, '--output_root', str(OUT),
               '--base_dir', str(ROOT / 'outputmeta6_try' / 'evaluator_models'),
               '--outer_epoch', '200', '--inner_epochs', '1000',
               '--inner_diff_steps', '-1', '--inner_lr', '0.001', '--lr_cond', '0.01',
               '--inner_reset', 'false', '--inner_batch_size', '32',
               '--inner_patience', '10', '--inner_delta', '0.000001',
               '--outer_early_stop', 'false', '--use_scheduler', 'false',
               '--fix_noise', 'true', '--num_gen', '1', '--seed', '3407',
               '--use_tsne', 'false', '--grad_diag', 'false',
               '--save_gen_epochs', '1', '10', '50', '100', '200']
    entry = dict(model=name, command=command, start=datetime.now().isoformat(), state='running')
    status.append(entry)
    (OUT / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
    print(f'START {name} {entry["start"]}', flush=True)
    with (OUT / 'logs' / f'{name}.log').open('w', encoding='utf-8') as log:
        log.write(json.dumps(entry, ensure_ascii=False) + '\n')
        log.flush()
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    entry.update(exit_code=result.returncode, end=datetime.now().isoformat(),
                 state='completed' if result.returncode == 0 else 'failed')
    (OUT / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
    print(f'END {name} exit={result.returncode} {entry["end"]}', flush=True)
print('BATCH COMPLETE', flush=True)
