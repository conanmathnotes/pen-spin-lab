"""Run the pre-selected second-stage six-target controller on all of block C.
Two simulations per sample, one through the upstream 60 s evaluator, then the
same continuous physics until first floor contact or one hour past the switch.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
import argparse,hashlib,time,json,csv
import numpy as np
import dynamics,sixscreen,sixfine,sixhour
from sixvalidate import COHORT,OUT,ROOT

def trial(task):
    seed,spec=task
    target=sixfine.cycle(spec)
    assert len(target)==48 and len(np.unique(target,axis=0))==6
    def builder(k,_):
        return target,500+(42-k-500)%48
    def plan(m,original,k,name):
        p,cut=builder(k,spec)
        return original[np.arange(cut)%48],p,cut
    with patch.object(dynamics,'plan',plan):
        short=dynamics.worker((ROOT,seed,'optimized',60))
    with patch.object(sixhour,'build',builder):
        extended=sixhour.measure((seed,{k:str(v) for k,v in short.items()}))
    assert short['phase']==extended['phase']
    extended.update(passed60=short['passed'],maintained60=short['maintained'],last10_at60=short['last10'])
    return extended

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    spec=json.loads((OUT/'sixselect.json').read_text())['winner']
    print('fixed for confirmation',spec,flush=True)
    path=OUT/'sixbest.csv'
    t=time.monotonic()
    rows={}
    with ProcessPoolExecutor(a.workers) as pool,path.with_suffix('.partial').open('w',newline='') as f:
        for fu in as_completed([pool.submit(trial,(seed,spec)) for seed in COHORT]):
            r=fu.result()
            if not rows:
                w=csv.DictWriter(f,fieldnames=list(r))
                w.writeheader()
            rows[r['seed']]=r
            w.writerow(r)
            f.flush()
            if len(rows)%16==0:print('best',len(rows),round(time.monotonic()-t),
                                      sum(x['passed60'] for x in rows.values()),
                                      sum(x['active_hour'] for x in rows.values()),flush=True)
    assert len(rows)==128
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r))
        w.writeheader()
        w.writerows(rows[s] for s in COHORT)
    info=dict(data=hashlib.sha256(path.read_bytes()).hexdigest(),
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              chosen=spec,elapsed_s=time.monotonic()-t,workers=a.workers,checked_at_60=len(rows))
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':main()
