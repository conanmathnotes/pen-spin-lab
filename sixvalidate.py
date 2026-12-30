"""Two finalists from the first six-pose screen, chosen before cohort C validation.
Primary = leave the previously tested final hold intact, merge poses 3 and 4
(zero-based) to 1/4 of the former and 3/4 of the latter. Secondary also changes
the last hold by mixing 1/4 of pose 7. Eight timed slots, six unique vectors.
"""
import csv,json,time,hashlib,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
import numpy as np
import dynamics,paired,sixscreen

PRIMARY=('merge',3,6,3,0)
SECONDARY=('merge',3,6,3,1)
VARIANTS={'primary':PRIMARY,'secondary':SECONDARY}
OUT=Path('results')
ROOT=Path('unitree')
COHORT=tuple(range(1034200,1034328))

def build(k,spec):
    c=sixscreen.cycle(spec)
    assert len(np.unique(c,axis=0))==6 and c.shape==(48,22)
    assert np.array_equal(c[:6],c[42:]) and np.array_equal(c[24:30],c[30:36])
    cut=500+(42-k-500)%48
    return c,cut

def run(task):
    s,mode=task
    def modified(m,original,k,name):
        right,cut=build(k,VARIANTS[name])
        return original[np.arange(cut)%48],right,cut
    with patch.object(dynamics,'plan',modified):
        return dynamics.worker((ROOT,s,mode,60))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    paired.verify(ROOT)
    with (OUT/'seven.csv').open() as f:
        refs={int(r['seed']):r for r in csv.DictReader(f) if r['mode']=='replace7_late'}
    jobs=[(s,key) for s in COHORT for key in VARIANTS]
    # Each run starts at release; no state cache is used for confirmation.
    rows=[]
    t=time.monotonic()
    path=OUT/'sixvalidate.csv'
    with ProcessPoolExecutor(a.workers) as pool,path.with_suffix('.partial').open('w',newline='') as f:
        for r in pool.map(run,jobs):
            ref=refs[r['seed']]
            assert r['phase']==int(ref['phase']) and r['cut_s']==float(ref['cut_s'])
            if not rows:
                writer=csv.DictWriter(f,fieldnames=list(r))
                writer.writeheader()
            rows.append(r)
            writer.writerow(r)
            f.flush()
            if len(rows)%64==0:print('runs',len(rows),round(time.monotonic()-t,1),flush=True)
    assert len(rows)==256
    path.with_suffix('.partial').replace(path)
    scores={name:{key:sum(r[key] for r in rows if r['mode']==name) for key in ('passed','maintained')} for name in VARIANTS}
    info=dict(data=hashlib.sha256(path.read_bytes()).hexdigest(),specs=VARIANTS,scores=scores,
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':main()
