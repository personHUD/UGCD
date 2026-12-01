"""Protocol checks against actual project data, without training."""
import json, tempfile
from pathlib import Path
import numpy as np
from common import install, ROOT

def main():
    import sys
    sys.path.insert(0,str(ROOT))
    from TSlib.lib import dataloader as dl
    original=dl._split_cluster_indices
    with tempfile.TemporaryDirectory() as tmp:
      for ds in ['etth1','etth2','AirQuality(bj)','AirQuality(Italian)','FD001']:
        previous=None; reference=None
        for ratio in [.25,.5,.75,1.]:
            dl._split_cluster_indices=original
            task=Path(tmp)/ds/str(ratio); task.mkdir(parents=True)
            install(dict(dataset=ds,fraction=ratio,subset_seed=3407),task)
            train,val,test,g=dl.real_data_loading(ds,'S' if ds in ['etth1','etth2'] else 'MS')
            full=dl.full_real_data_loading(ds)[3]
            assert len(g)==len(full)
            split=json.loads((task/'split.json').read_text(encoding='utf-8'))
            assert all(np.isfinite(x).all() for x in [train,val,test,g,full])
            assert len(g)==len(split['train'][split['generation_cluster']])
            if previous:
                assert all(set(a)<=set(b) for a,b in zip(previous,split['train']))
                assert reference==(split['val'],split['test'])
            if ratio==1:
                base=original(split['cluster_sizes'],ds,'train_only_g')
                assert split['train']==[x.tolist() for x in base[0]]
            previous=split['train']; reference=(split['val'],split['test'])
        print('PASS',ds,'nested subsets, fixed validation/test, aligned conditions, fraction=1')
    dl._split_cluster_indices=original
if __name__=='__main__': main()
