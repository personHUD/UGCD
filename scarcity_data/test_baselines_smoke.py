"""Isolated baseline smoke tests; shortened budgets are process-local only."""
import argparse,configparser,json,os,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def child(manifest):
    import worker
    original_load=worker.load
    def load(name,path):
        mod=original_load(name,path)
        if name=='gan_config':
            cls=mod.ConfigLoader
            def config(path):
                opt=cls(path); opt.iteration=1; return opt
            mod.ConfigLoader=config
        elif name=='timevae_runner':
            train=mod.train_vae
            def short_train(*args,**kw):
                kw['max_epochs']=1; return train(*args,**kw)
            mod.train_vae=short_train
        elif name=='diffusion_ts_runner':
            read=mod.load_yaml_config
            def config(path):
                cfg=read(path); cfg['solver']['max_epochs']=2; cfg['solver']['save_cycle']=1
                cfg['solver']['gradient_accumulate_every']=1
                cfg['model']['params']['sampling_timesteps']=5
                return cfg
            mod.load_yaml_config=config
        return mod
    worker.load=load; sys.argv=['worker',str(manifest)]; worker.main()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--worker',type=Path)
    p.add_argument('--output',type=Path,default=HERE/'runs/baseline_smoke')
    a=p.parse_args()
    if a.worker: child(a.worker); return
    from common import write
    rows=[]
    for ds in ['etth1','etth2','AirQuality(bj)','AirQuality(Italian)','FD001']:
        for method in ['TimeGAN','TimeVAE','Diffusion-TS']:
            task=a.output.resolve()/ds/method; task.mkdir(parents=True,exist_ok=True)
            spec=dict(dataset=ds,fraction=.25,seed=3407,subset_seed=3407,device='cuda:0',stage=method,work=str(task),smoke=True)
            manifest=task/'manifest.json'; write(manifest,spec)
            with (task/'run.log').open('w',encoding='utf-8') as log:
                result=subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',str(manifest)],stdout=log,stderr=subprocess.STDOUT)
            row=dict(dataset=ds,method=method,returncode=result.returncode,log=str(task/'run.log'))
            if result.returncode==0:
                import numpy as np
                x=np.load(task/'generated.npy'); row.update(shape=list(x.shape),finite=bool(np.isfinite(x).all()))
            rows.append(row); write(a.output.resolve()/'summary.json',rows); print(row,flush=True)
    if any(r['returncode'] for r in rows): raise SystemExit(1)
if __name__=='__main__': main()
