"""Fresh validation following the pose-7 observation in omit.csv.
Seeds 1034200..1034327. Same 48-tick cycle and initial phase in every case.
Use the preceding target instead of pose 7 from release or after the catch.
Pose 2 is a control that previously failed 32/32. Include all failed catches.
"""
import argparse,csv,json,hashlib
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import paired,dynamics
MODES=('normal','replace7_early','replace7_late','replace2_late')

def run(seed):
    out=[]
    for mode in MODES:
        def edit(m,original,k,name):
            pose=2 if name=='replace2_late' else 7
            cut=0 if name.endswith('early') else 500+(6*pose-k-500)%48
            cycle=np.roll(original,-cut,axis=0)
            mask=((k+cut+np.arange(48))%48)//6==pose
            cycle[mask]=original[(6*pose-1-k)%48]
            assert mask.sum()==6 and len(np.unique(cycle,axis=0))==7
            return original[np.arange(cut)%48],cycle,cut
        if mode=='normal':
            r=dynamics.worker((Path('unitree'),seed,'normal',60))
        else:
            with patch.object(dynamics,'plan',edit):
                r=dynamics.worker((Path('unitree'),seed,mode,60))
        out.append(r)
    assert len(set(r['phase'] for r in out))==1
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    paired.verify(Path('unitree'))
    with ProcessPoolExecutor(a.workers) as pool:
        rows=[r for group in pool.map(run,range(1034200,1034328)) for r in group]
    assert len(rows)==512
    path=Path('results/seven.csv')
    with path.with_suffix('.partial').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.partial').replace(path)
    scores={}
    win=lambda mode:{r['seed'] for r in rows if r['mode']==mode and r['passed']}
    base=win('normal')
    for mode in MODES:
        success=win(mode)
        scores[mode]=dict(passed=len(success),retained=len(success&base),lost=len(base-success),
                          gained=len(success-base),maintained=sum(r['maintained'] for r in rows if r['mode']==mode))
    info=dict(data=hashlib.sha256(path.read_bytes()).hexdigest(),scores=scores,
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':main()
