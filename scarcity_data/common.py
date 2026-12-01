"""Process-local scarcity protocol; existing source files remain unchanged."""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)

def install(s, task):
    import numpy as np
    sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'one_shot_runs')]
    from TSlib.lib import dataloader as dl
    original = dl._split_cluster_indices
    def split(sizes, dataset, protocol):
        if dataset != s['dataset'] or protocol != 'train_only_g':
            raise ValueError('Dataset/protocol mismatch')
        train, val, test, cluster, _ = original(sizes, dataset, protocol)
        selected = []
        for k, ids in enumerate(train):
            n = int(len(ids)*s['fraction'])
            if n < 2: raise ValueError('Fewer than two samples in a cluster')
            order = np.random.default_rng(np.random.SeedSequence([s['subset_seed'], k])).permutation(ids)
            selected.append(np.sort(order[:n]))
        result = selected, val, test, cluster, selected[cluster].copy()
        dl._assert_disjoint_split(*result)
        record = dict(cluster_sizes=sizes, train=[x.tolist() for x in selected],
                      val=[x.tolist() for x in val], test=[x.tolist() for x in test], generation_cluster=cluster)
        record['sha256'] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        write(task/'split.json', record)
        return result
    dl._split_cluster_indices = split
    dl.SCALER_SAVE_DIR = str(task/'dataset_scalers')
    Path(dl.SCALER_SAVE_DIR).mkdir(exist_ok=True)
    return dl

