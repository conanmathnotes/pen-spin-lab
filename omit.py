"""After the single-skip experiment, remove each gesture on EVERY cycle.
All conditions enter at the same boundary as the corresponding one-off test.
Delete = jump over one pose each cycle (840 ms). Extend = maintain the previous
target for its extra slot (960 ms). Neither changes the original catch.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import csv,json,argparse,hashlib
import numpy as np
import paired,dynamics

def test(job):
    seed,phase,kind,pose=job
    cut=500+(pose*6-phase-500)%48
    def select(m,original,k,mode):
        assert k==phase and (k+cut)%48==6*pose
        p=original[(cut+6*np.arange(8))%48]
        if kind=='delete':
            p=p[1:]
        else:
            assert kind=='extend'
            p[0]=p[-1]
        assert len(np.unique(p,axis=0))==7
        return original[np.arange(cut)%48],np.repeat(p,6,axis=0),cut
    with patch.object(dynamics,'plan',select):
        r=dynamics.worker((Path('unitree'),seed,kind,60))
    return dict(pose=pose,**r)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    a=parser.parse_args()
    paired.verify(Path('unitree'))
    out=Path('results')
    with (out/'jump.csv').open() as f:
        controls={int(r['seed']):int(r['phase']) for r in csv.DictReader(f) if int(r['mode'])==0}
    jobs=[(s,k,kind,i) for s,k in controls.items() for kind in ('delete','extend') for i in range(8)]
    assert len(jobs)==512
    with ProcessPoolExecutor(a.workers) as pool:
        rows=list(pool.map(test,jobs))
    path=out/'omit.csv'
    with path.with_suffix('.partial').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.partial').replace(path)
    totals={d:[sum(r['maintained'] for r in rows if r['mode']==d and r['pose']==i)
               for i in range(8)] for d in ('delete','extend')}
    info=dict(data=hashlib.sha256(path.read_bytes()).hexdigest(),maintained=totals,
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':main()
