"""Follow-up to the asymmetric +/-6 ticks in jump.csv.
For each of eight target changes find its first full boundary at or after
10 seconds. Repeat the preceding pose once (-6) or skip the planned pose (+6).
Reuse the 64 exact matches in jump.csv and simulate the other 448 combinations.
"""
import argparse,csv,hashlib,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
import paired,dynamics

def trial(job):
    seed,phase,delta,pose=job
    cut=500+(pose*6-phase-500)%48
    assert 500<=cut<548 and (phase+cut)%48==6*pose
    def switch(model,original,k,mode):
        assert k==phase and int(mode)==delta
        return original[np.arange(cut)%48],np.roll(original,-(cut+delta),axis=0),cut
    with patch.object(dynamics,'plan',switch):
        return dynamics.worker((Path('unitree'),seed,str(delta),60))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    paired.verify(Path('unitree'))
    out=Path('results')
    rows=[]
    todo=[]
    with (out/'jump.csv').open() as f:
        for r in csv.DictReader(f):
            k,s,delta=int(r['phase']),int(r['seed']),int(r['mode'])
            if abs(delta)!=6:continue
            first=(k+round(50*float(r['cut_s'])))%48//6
            rows.append(dict(pose=first,reused=1,**r))
            todo.extend((s,k,delta,i) for i in range(8) if i!=first)
    assert len(rows)==64 and len(todo)==448
    with ProcessPoolExecutor(a.workers) as pool:
        for task,r in zip(todo,pool.map(trial,todo)):
            rows.append(dict(pose=task[3],reused=0,**r))
    rows.sort(key=lambda r:(int(r['seed']),int(r['mode']),int(r['pose'])))
    assert len({(int(r['seed']),int(r['mode']),int(r['pose'])) for r in rows})==512
    path=out/'boundaries.csv'
    with path.with_suffix('.partial').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.partial').replace(path)
    totals={d:[sum(int(r['maintained']) for r in rows if int(r['mode'])==d and r['pose']==i)
               for i in range(8)] for d in [-6,6]}
    info=dict(data=hashlib.sha256(path.read_bytes()).hexdigest(),maintained=totals,
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':main()
