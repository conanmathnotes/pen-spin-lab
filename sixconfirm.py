"""Final local six-pose candidate, validated without a state cache."""
import argparse,csv,json,hashlib,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
from sixvalidate import COHORT,OUT
import sixbest,sixlocal,sixfine
def run(job):
    with patch.object(sixfine,'cycle',sixlocal.cycle):
        return sixbest.trial(job)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    spec=json.loads((OUT/'sixlocal.json').read_text())['winner']
    assert spec[0]=='local'
    print('locked',spec,flush=True)
    path=OUT/'sixconfirm.csv'
    t=time.monotonic()
    out={}
    with ProcessPoolExecutor(a.workers) as pool,path.with_suffix('.partial').open('w',newline='') as f:
        for job in as_completed([pool.submit(run,(s,spec)) for s in COHORT]):
            r=job.result()
            if not out:
                w=csv.DictWriter(f,fieldnames=list(r))
                w.writeheader()
            out[r['seed']]=r
            w.writerow(r)
            f.flush()
            if len(out)%16==0:
                print(len(out),round(time.monotonic()-t),sum(x['passed60'] for x in out.values()),
                      sum(x['active_hour'] for x in out.values()),flush=True)
    assert len(out)==128
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r))
        w.writeheader()
        w.writerows(out[s] for s in COHORT)
    info=dict(data=hashlib.sha256(path.read_bytes()).hexdigest(),
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              chosen=spec,elapsed_s=time.monotonic()-t,workers=a.workers,checked_at_60=len(out))
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':main()
