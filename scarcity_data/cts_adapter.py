"""CTS adapter using only the installed scarcity split and explicit local modules."""
import json
import numpy as np
import torch
from common import ROOT, load, write


def run_cts(s, task, g, dl, feature):
    split_before = json.loads((task/'split.json').read_text())
    full = dl.full_real_data_loading(s['dataset'])[3]
    split_after = json.loads((task/'split.json').read_text())
    if split_before != split_after:
        raise ValueError('CTS target/condition split mismatch')
    ds = s['dataset']
    if ds in ('etth1', 'etth2'):
        target = full[:, :, -1:] if feature == 'S' else full
        columns = list(range(6))
    elif ds == 'AirQuality(bj)':
        target = full[:, :, [7]]
        columns = [0, 1, 2, 3, 4]
    elif ds == 'AirQuality(Italian)':
        target = full[:, :, [1, 2]] if feature in ('M', 'MS') else full[:, :, 1:2]
        columns = [9, 10, 11, 14]
    elif ds == 'FD001':
        target = full[:, :, :-1] if feature == 'MS' else (full[:, :, -1:] if feature == 'S' else full[:, :, :-2])
        columns = [full.shape[-1]-1]
    else:
        raise ValueError(ds)
    if target.shape != g.shape or not np.allclose(target, g, rtol=1e-6, atol=1e-7):
        raise ValueError('CTS generated feature selection or sample order mismatch')
    condition = load('scarcity_cts_conditions', ROOT/'model/CTD_Mamba_Diff/lib/condition.py')
    c = np.asarray(condition.build_conditions(ds, ori_data=full), dtype=np.float32)
    if c.shape != (len(g), g.shape[1], len(columns)) or not np.isfinite(c).all():
        raise ValueError('Invalid CTS conditions')
    c = c.mean(axis=1)
    mod = load('scarcity_cts_model', ROOT/'model/CTS/cts.py')
    # Fail visibly rather than silently changing the comparison to linear regression.
    from sklearn.tree import DecisionTreeRegressor
    def strict_mapping(conditions, mu):
        return DecisionTreeRegressor(random_state=3407, min_samples_leaf=2).fit(conditions, mu)
    mod.CTSGenerator._fit_mapping = staticmethod(strict_mapping)
    model = mod.CTSGenerator(g.shape[1], g.shape[2], device=s['device'])
    model.fit_vae(g, epochs=s.get('cts_epochs', 200), batch_size=min(64, len(g)), seed=s['seed'])
    model.fit_conditions(c, seed=s['seed'])
    x = model.generate(c, anchors=np.arange(len(g)), seed=s['seed']+1)
    if x.shape != g.shape or not np.isfinite(x).all():
        raise ValueError('CTS output does not match one times train_data_g')
    np.save(task/'generated.npy', x)
    np.save(task/'conditions.npy', c)
    torch.save(dict(vae=model.vae.state_dict(), mu=model.mu, logvar=model.logvar,
                    labels=model.labels, centers=model.centers, conditions=c,
                    seq_len=g.shape[1], channels=g.shape[2], latent_dim=model.latent_dim,
                    manifest=s), task/'checkpoint.pt')
    write(task/'cts_protocol.json', dict(feature_mode=feature, shape=list(x.shape),
          condition_columns=columns, condition_shape=list(c.shape), condition_reduction='time_mean',
          split_sha256=split_before['sha256'], generate_times=1, mapping='DecisionTreeRegressor',
          epochs=s.get('cts_epochs',200), latent_dim=32, hidden_dim=256, n_clusters=5,
          k1=2,k2=8,lr=0.001,beta=0.001,batch_size=min(64,len(g))))
