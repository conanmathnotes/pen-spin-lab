"""Can six distinct targets work longer at a different speed?
Freeze the two six-target angle tables from cohort A. Test slot lengths from
100 ms to 180 ms (in 20 ms increments), keeping the very same entry point.
Use 12 further baseline successes in A for selection. Choose the best number
still active at 180 s, then summed time off the floor, then proximity to
120 ms and the original order. This is a follow-up, not a preregistered arm
of the original paired one-hour trial.
"""
import json,csv,hashlib,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sixselect import results,rank
import sixfine,sixscreen as sc
from sixvalidate import PRIMARY

def paced(spec,ticks):
    seq=sixfine.cycle(spec)
    assert len(seq)==48 and np.array_equal(seq,np.repeat(seq[::6],6,axis=0))
    return np.repeat(seq[::6],ticks,axis=0)

def task(j):
    spec,width,seeds=j
    seq=paced(spec,width)
    vals=[sc.test_one(s,seq,180) for s in seeds]
    return dict(spec=json.dumps(spec,separators=(',',':')),width=width,n=len(vals),horizon=180,
                kept=sum(v[0] for v in vals),floor_free=sum(v[1]==180 for v in vals),
                total_time=sum(v[1] for v in vals),shots=json.dumps(vals,separators=(',',':')))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    seeds=sorted(int(r['seed']) for r in results('paired') if r['mode']=='baseline' and int(r['passed']))[28:40]
    alt=json.loads((sc.OUT/'sixselect.json').read_text())['winner']
    jobs=[(spec,width,seeds) for width in (6,7,8,9,5) for spec in (PRIMARY,alt)]
    path=sc.OUT/'sixpace.csv'
    with ProcessPoolExecutor(a.workers) as pool,path.with_suffix('.partial').open('w',newline='') as f:
        data=[]
        for r in pool.map(task,jobs):
            if not data:
                w=csv.DictWriter(f,fieldnames=list(r))
                w.writeheader()
            data.append(r)
            w.writerow(r)
            f.flush()
            print(r['spec'],r['width'],r['kept'],round(r['total_time']),flush=True)
    winner=min(data,key=lambda r:(*rank(r),abs(r['width']-6)))
    info=dict(seeds=seeds,winner=json.loads(winner['spec']),ticks=winner['width'],
              data=hashlib.sha256(path.with_suffix('.partial').read_bytes()).hexdigest(),
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path.with_suffix('.partial').replace(path)
    print(info,flush=True)
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':main()
