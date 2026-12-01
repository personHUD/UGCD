"""Isolated scarcity experiment launcher. Dry-run is the safe default."""
import argparse, csv, hashlib, json, subprocess, sys
from pathlib import Path
from common import ROOT, load, write
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',default=['etth1'])
    p.add_argument('--models',nargs='+',default=['DLinear'])
    p.add_argument('--fractions',nargs='+',type=float,default=[.25,.5,.75,1.])
    p.add_argument('--seeds',nargs='+',type=int,default=[3407,42,2026])
    p.add_argument('--subset-seed',type=int,default=None,help='Default: same as training seed')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--methods',nargs='+',choices=['Meta7','TimeGAN','TimeVAE','Diffusion-TS','CTS'],default=['Meta7','TimeGAN','TimeVAE','Diffusion-TS'])
    p.add_argument('--stages',nargs='+',choices=['prepare','vae','ctd','baselines','meta','evaluate'],default=['prepare','vae','ctd','baselines','meta','evaluate'])
    p.add_argument('--output',type=Path,default=HERE/'runs')
    p.add_argument('--ddim-steps',type=int,default=50); p.add_argument('--grad-steps',type=int,default=11)
    p.add_argument('--cts-epochs',type=int,default=200)
    p.add_argument('--eval-epochs',type=int,default=200)
    p.add_argument('--execute',action='store_true',help='Actually launch training; otherwise print plan')
    p.add_argument('--meta-args',nargs=argparse.REMAINDER,default=[])
    a=p.parse_args()
    if a.cts_epochs < 1: p.error('cts-epochs must be positive')
    if any(not 0<r<=1 for r in a.fractions): p.error('fractions must be in (0,1]')
    sys.path.insert(0,str(ROOT/'one_shot_runs'))
    forbidden={'--dataset','--model_names','--seed','--num_gen','--ctd_checkpoint','--output_root','--base_dir','--mode'}
    if any(x.split('=')[0] in forbidden for x in a.meta_args): p.error('meta-args cannot override experiment protocol')
    presets=load('scarcity_best',ROOT/'one_shot_runs/run_full_best.py').BEST_PARAMS
    for m in a.models:
        if m not in presets or any(d not in presets[m] for d in a.datasets): p.error('Unknown model/dataset preset')
    # Fingerprint executable source/configs so an edited experiment cannot silently reuse old results.
    # Preserve this batch's CTD settings independently of shared config edits.
    import os, shutil
    config_root = ROOT/'model/CTD_Mamba_Diff/config'
    frozen_root = a.output.resolve()/'ctd_config_snapshot'
    if a.execute and not frozen_root.exists():
        if a.output.exists() and any(a.output.rglob('manifest.json')):
            p.error('Existing batch needs an audited original-config snapshot')
        frozen_root.mkdir(parents=True)
        for f in config_root.glob('*.conf'):
            shutil.copy2(f, frozen_root/f.name)
        write(frozen_root/'sha256.json', {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in frozen_root.glob('*.conf')})
    if frozen_root.exists():
        hashes = json.loads((frozen_root/'sha256.json').read_text(encoding='utf-8'))
        for name, digest in hashes.items():
            if hashlib.sha256((frozen_root/name).read_bytes()).hexdigest() != digest:
                p.error('Batch CTD snapshot changed: ' + name)
        os.environ['SCARCITY_CTD_CONFIG_ROOT'] = str(frozen_root)
        print('Using frozen batch CTD configs: ' + str(frozen_root), flush=True)
    else:
        os.environ.pop('SCARCITY_CTD_CONFIG_ROOT', None)
    h=hashlib.sha256()
    for base in [HERE,ROOT/'src',ROOT/'TSlib',ROOT/'model/CTD_Mamba_Diff',ROOT/'model/CTS',ROOT/'configs',ROOT/'one_shot_runs',ROOT/'scripts',ROOT.parent/'model/TimeGAN',ROOT.parent/'model/TimeVAE',ROOT.parent/'model/Diffusion-TS']:
        import os
        for directory, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in ('runs','outputs','output','__pycache__','.git','vae_latent_runs','diffusion_runs','runs_full','evaluations_full','artifacts','backups','node_modules'))
            for name in sorted(files):
                f=Path(directory)/name
                if f.suffix in ('.py','.conf','.yaml'):
                    h.update(str(f).encode()); h.update((frozen_root/f.name).read_bytes() if f.parent == config_root and (frozen_root/f.name).is_file() else f.read_bytes())
    paths={'etth1':'ETT/output/ETTh1','etth2':'ETT/output/ETTh2','AirQuality(bj)':'AirQuality(bj)/output','AirQuality(Italian)':'AirQuality(Italian)/output','FD001':'C-MAPSS/output'}
    for ds in a.datasets:
        names=['FD001_degraded.npy','FD001_normal.npy'] if ds=='FD001' else ['cluster_0.npy','cluster_1.npy','cluster_2.npy']
        for name in names:
            f=ROOT/'dataProcess'/paths[ds]/name
            h.update(str(f).encode()); h.update(f.read_bytes())
    code_hash=h.hexdigest()
    for ds in a.datasets:
      for r in a.fractions:
       for seed in a.seeds:
        subset=a.subset_seed if a.subset_seed is not None else seed
        work=a.output.resolve()/ds/f'fraction_{r:g}'/f'subset_{subset}_seed_{seed}'
        common=dict(dataset=ds,fraction=r,seed=seed,subset_seed=subset,device=a.device,work=str(work),code_hash=code_hash,methods=a.methods,ddim_steps=a.ddim_steps,grad_steps=a.grad_steps,eval_epochs=a.eval_epochs,meta_args=a.meta_args,cts_epochs=a.cts_epochs)
        jobs=[('prepare',work/'prepare',{})]
        arches={tuple(presets[m][ds]) for m in a.models}
        for arch in sorted(arches) if 'Meta7' in a.methods else []:
            name='latent%d_layers%d_steps%d'%arch
            for stage in ('vae','ctd'): jobs.append((stage,work/'components'/name/stage,dict(architecture=arch,arch_name=name)))
        for method in a.methods:
            if method!='Meta7': jobs.append((method,work/'baselines'/method,{}))
        for model in a.models:
            arch=presets[model][ds]; extra=dict(model=model,architecture=arch,arch_name='latent%d_layers%d_steps%d'%arch)
            if 'Meta7' in a.methods: jobs.append(('meta',work/'meta'/model,extra))
            jobs.append(('evaluate',work/'evaluation'/model,extra))
        for stage,task,extra in jobs:
            if ('baselines' if stage in a.methods and stage!='Meta7' else stage) not in a.stages: continue
            spec=json.loads(json.dumps(dict(common,stage=stage,**extra)))
            print(f'{ds} fraction={r:g} seed={seed} {stage} {extra.get("model",extra.get("arch_name",""))}',flush=True)
            if not a.execute: continue
            task.mkdir(parents=True,exist_ok=True)
            done=task/'done.json'; manifest=task/'manifest.json'
            if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8'))!=spec:
                raise RuntimeError(f'Configuration changed; choose a new --output: {task}')
            if done.exists():
                try:
                    completed = json.loads(done.read_text(encoding='utf-8'))
                except (ValueError, UnicodeError) as error:
                    raise RuntimeError(f'Corrupt completion marker after interrupted write: {done}. Audit task artifacts before retry; do not treat this stage as complete.') from error
                if completed == spec:
                    print('  SKIP completed', flush=True)
                    continue
            write(manifest,spec)
            with (task/'run.log').open('w',encoding='utf-8') as log:
                result=subprocess.run([sys.executable,'-B','-u',str(HERE/'worker.py'),str(manifest)],stdout=log,stderr=subprocess.STDOUT)
            if result.returncode or not done.exists(): raise RuntimeError(f'Stage failed; inspect {task / "run.log"}')
    if a.execute: summarize(a.output)

def summarize(root):
    rows=[]
    for result in root.rglob('evaluation/*/results/results.json'):
        s=json.loads((result.parents[1]/'manifest.json').read_text(encoding='utf-8'))
        for row in json.loads(result.read_text(encoding='utf-8')):
            rows.append(dict(row,train_fraction=s['fraction'],subset_seed=s['subset_seed']))
    if not rows: return
    with (root/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows)))); w.writeheader(); w.writerows(rows)
    from statistics import mean,stdev
    groups={}
    for row in rows:
        if row['status']=='OK': groups.setdefault((row['dataset'],row['downstream_model'],row['generation_method'],row['train_fraction']),[]).append(row)
    output=[]
    for key,group in groups.items():
        row=dict(zip(['dataset','model','method','train_fraction'],key),n=len(group))
        for metric in ['test_mae','test_rmse','test_mape']:
            v=[float(x[metric]) for x in group]; row[metric+'_mean']=mean(v); row[metric+'_std']=stdev(v) if len(v)>1 else None
        output.append(row)
    write(root/'summary.json',output)

if __name__=='__main__': main()



