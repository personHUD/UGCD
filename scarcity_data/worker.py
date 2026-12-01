"""One fresh process per dataset/fraction/seed/stage."""
import argparse, configparser, json, os, sys
from pathlib import Path
from common import ROOT, install, load, write

def main():
    p=argparse.ArgumentParser(); p.add_argument('manifest', type=Path); a=p.parse_args()
    s=json.loads(a.manifest.read_text(encoding='utf-8')); task=a.manifest.resolve().parent
    os.chdir(task); os.environ['MPLBACKEND']='Agg'; sys.dont_write_bytecode=True
    if s['device']=='cpu': os.environ['CUDA_VISIBLE_DEVICES']=''
    dl=install(s, task)
    import numpy as np
    import torch, random
    # Initialize PyTorch 2.1 Dynamo before third-party modules populate torch namespaces.
    # Adam lazily imports it even in eager mode; do not patch inspect or optimizer math.
    import torch._dynamo
    random.seed(s['seed']); np.random.seed(s['seed']); torch.manual_seed(s['seed'])
    if s['device'].startswith('cuda'):
        if not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
        torch.cuda.set_device(torch.device(s['device']))
        torch.cuda.manual_seed_all(s['seed'])
    ds=s['dataset']; stage=s['stage']; work=Path(s['work'])
    cfg=configparser.ConfigParser(); cfg.read(Path(os.environ.get('SCARCITY_CTD_CONFIG_ROOT', str(ROOT/'model/CTD_Mamba_Diff/config')))/('C-MAPSS.conf' if ds=='FD001' else ds+'.conf'), encoding='utf-8')
    feature=cfg.get('Data','feature_mode')
    train,val,test,g=dl.real_data_loading(ds,feature)
    if not all(np.isfinite(x).all() for x in (train,val,test,g)): raise ValueError('Nonfinite data')
    write(task/'counts.json',dict(train=len(train),val=len(val),test=len(test),generation=len(g)))
    if stage=='prepare':
        full=dl.full_real_data_loading(ds)[3]
        assert len(full)==len(g)
        np.savez_compressed(task/'data.npz',train=train,val=val,test=test,train_g=g,conditions_source=full)
    elif stage in ('vae','ctd'):
        d,l,t=s['architecture']; component=work/'components'/s['arch_name']
        for sec,key,v in [('Data','data_name',ds),('Model','vae_latent_dim',d),('Model','mamba_num_layers',l),('Model','diffusion_steps',t),('Hardware','device',s['device']),('Training','batch_size',min(cfg.getint('Training','batch_size'),len(g))),('Paths','condition_vae_ckpt',component/'vae/vae_best.pth'),('Paths','checkpoint_dir',component/'ctd/checkpoint'),('Paths','generated_data_dir',task/'generated')]: cfg.set(sec,key,str(v))
        with (task/'effective.conf').open('w',encoding='utf-8') as f: cfg.write(f)
        spec=dict(dataset=ds,latent_dim=d,layers=l,steps=t,seed=s['seed'],device=s['device'],smoke=False)
        if stage=='vae': mod=load('scarcity_vae',ROOT/'one_shot_runs/train_vae_latent_sweep.py')
        else:
            mod=load('scarcity_diffusion',ROOT/'one_shot_runs/train_diffusion_sweep.py')
            vp=component/'vae/vae_best.pth'; spec.update(vae_checkpoint=str(vp),vae_sha256=mod.digest(vp))
        write(task/'worker.json',spec); mod.worker(task/'worker.json')
    elif stage=='meta':
        component=work/'components'/s['arch_name']
        argv=['--dataset',ds,'--model_names',s['model'],'--device',s['device'],'--seed',str(s['seed']),'--ctd_checkpoint',str(component/'ctd/checkpoint/CTD_Mamba_best.pth'),'--output_root',str(task/'output'),'--base_dir',str(task/'initial_models'),'--mode','full','--num_gen','1','--ddim_grad_steps',str(s['ddim_steps']),'--denoise_grad_steps',str(s['grad_steps']),'--meta_interval','1','--use_tsne','false','--evaluate_downstream','true']
        argv+=s['meta_args']
        # Resume only this task's online state; the engine validates its signature.
        checkpoint = task/'output'/ds/s['model']/'last.pth'
        if checkpoint.is_file() and not any(arg.split('=')[0]=='--resume' for arg in argv):
            argv.extend(['--resume', str(checkpoint)])
            print(f'[Scarcity resume] {checkpoint}', flush=True)
        spec=dict(project_root=str(ROOT),engine=str(ROOT/'src/meta7/engine_one_shot.py'),dataset=ds,model=s['model'],seed=s['seed'],device=s['device'],ctd_config=str(component/'ctd/effective.conf'),engine_args=argv,save_gen_interval=10)
        write(task/'launch.json',spec)
        # Keep engine source/signature unchanged so existing online states remain valid.
        import progress_tracking
        import time
        original_install = progress_tracking.install
        def install_with_save_retry(engine, interval):
            original_install(engine, interval)
            save_online = engine.MetaCondOptSampler._save_online
            def save_with_retry(self):
                for attempt in range(12):
                    try:
                        return save_online(self)
                    except PermissionError as error:
                        if getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == 11:
                            raise
                        print(f'[Checkpoint retry] Windows file access error; attempt {attempt+1}/12', flush=True)
                        time.sleep(min(0.1 * (2 ** attempt), 1.0))
            engine.MetaCondOptSampler._save_online = save_with_retry
        progress_tracking.install = install_with_save_retry
        try:
            load('scarcity_run',ROOT/'one_shot_runs/run.py').worker(task/'launch.json')
        finally:
            progress_tracking.install = original_install
        files=list((task/'output').rglob('cond_opt_gen.npy'))
        if len(files)!=1: raise RuntimeError(f'Expected one final generation, got {files}')
        x=np.load(files[0]); validate(x,g); np.save(task/'generated.npy',x)
    elif stage=='CTS':
        from cts_adapter import run_cts
        run_cts(s,task,g,dl,feature)
    elif stage in ('TimeGAN','TimeVAE','Diffusion-TS'):
        baseline(s,task,g)
    elif stage=='evaluate':
        import shutil
        dest=task/'configs'/ds; dest.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/'configs'/ds/(s['model']+'.conf'),dest)
        mod=load('scarcity_eval',ROOT/'scripts/evaluate_all_generators.py')
        mod.DEFAULT_METHODS = (*mod.DEFAULT_METHODS, 'CTS')
        reference = work/'meta'/s['model']/'generated.npy' if 'Meta7' in s['methods'] else work/'baselines'/s['methods'][0]/'generated.npy'
        mod.meta7_reference=lambda *args: reference
        mod.generator_path=lambda root,method,dataset: work/'baselines'/method/'generated.npy'
        for method in s['methods']:
            path=mod.meta7_reference() if method=='Meta7' else mod.generator_path(None,method,ds)
            validate(np.load(path),g)
        sys.argv=['evaluate','--dataset',ds,'--models',s['model'],'--methods',*s['methods'],'--meta7-run',str(work),'--output',str(task/'results'),'--device',s['device'],'--seed',str(s['seed']),'--max-epochs',str(s['eval_epochs']),'--retry-failed']
        mod.main()
        rows=json.loads((task/'results/results.json').read_text(encoding='utf-8'))
        if not rows or any(r['status']!='OK' for r in rows): raise RuntimeError('Evaluation contains failed rows')
    write(task/'done.json',s)

def validate(x,g):
    import numpy as np
    if x.shape!=g.shape or not np.isfinite(x).all(): raise ValueError(f'Generated shape/finiteness mismatch: {x.shape}, expected {g.shape}')

def baseline(s,task,g):
    import numpy as np
    name=s['stage']; ds=s['dataset']; folder=ROOT.parent/'model'/name
    sys.path.insert(0,str(folder))
    if name=='TimeGAN':
        mod=load('gan_config',folder/'config_loader.py')
        cfg=configparser.ConfigParser(); cfg.read(folder/'config'/(ds+'.conf'),encoding='utf-8')
        cfg.set('System','outf',str(task/'weights')); cfg.set('System','manualseed',str(s['seed'])); cfg.set('Training','resume',''); cfg.set('Training','batch_size',str(min(len(g),cfg.getint('Training','batch_size'))))
        cfg.set('System','device','gpu' if s['device'].startswith('cuda') else 'cpu'); cfg.set('System','gpu_ids',s['device'].split(':')[-1] if ':' in s['device'] else '')
        with (task/'gan.conf').open('w',encoding='utf-8') as f: cfg.write(f)
        opt=mod.ConfigLoader(str(task/'gan.conf')); opt.generate_times=1
        from lib.timegan import TimeGAN
        model=TimeGAN(opt,g); model.train(); x=np.asarray(model.generated_data)
    elif name=='TimeVAE':
        mod=load('timevae_runner',folder/'run_time_vae.py')
        from lib import vae_utils
        seed_fn=vae_utils.set_seeds
        vae_utils.set_seeds=lambda seed=3407: seed_fn(s['seed'])
        original=mod.ConfigLoader
        def config(path):
            opt=original(path); opt.MODELS_DIR=str(task/'weights'); return opt
        mod.ConfigLoader=config; mod.plot_samples=lambda **kw: None; mod.plot_latent_space_samples=lambda **kw: None
        _,x=mod.run_timevae(ds,generate_times=1)
    else:
        mod=load('diffusion_ts_runner',folder/'run_diffusion_ts.py')
        from argparse import Namespace
        import torch
        cfg=mod.load_yaml_config(str(folder/'Config'/(ds+'.yaml')))
        cfg=mod._resolve_placeholders(cfg,ds); cfg['generate_times']=1
        cfg['solver']['results_folder']=str(task/'checkpoints')
        cfg['dataloader']['batch_size']=min(len(g),cfg['dataloader']['batch_size'])
        cfg['dataloader']['train_dataset']['params']['seed']=s['seed']
        args=Namespace(dataset_name=ds,save_dir=str(task),mode='train',gpu=0,milestone=10)
        device=torch.device(s['device']); mod.run_train(cfg,args,device)
        args.milestone=cfg['solver']['max_epochs']//cfg['solver']['save_cycle']
        if args.milestone<1: raise ValueError('Diffusion-TS has no saved milestone')
        args.mode='sample'; mod.visualization=lambda *args,**kw: None
        mod.run_sampling(cfg,args,device); x=np.load(task/(ds+'.npy'))
    validate(x,g); np.save(task/'generated.npy',x)

if __name__=='__main__': main()


