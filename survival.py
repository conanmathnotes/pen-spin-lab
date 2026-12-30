"""Extension after a late fall in the 16-drop pilot. All minute successes.
Record the first geometric floor contact on the 5 ms grid. Do not reset.
Cross-check the 60 s scores and the pilot 600 s censoring. Rerun the pilot
seed for the prefix check, but never add duplicate observations to the count.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv,json,hashlib,time
from dynamics import worker
from paired import verify

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    root=Path('unitree')
    verify(root)
    out=Path('results')
    with (out/'paired.csv').open() as f:
        base={int(r['seed']):float(r['turns']) for r in csv.DictReader(f)
              if r['mode']=='baseline' and int(r['passed'])}
    assert len(base)==111
    with (out/'long.csv').open() as f:
        pilot={(int(r['seed']),int(r['seconds'])):r for r in csv.DictReader(f)}
    path=out/'survival.csv'
    jobs=[(root,s,'normal',3600) for s in sorted(base)]
    started=time.monotonic()
    allrows=[]
    with ProcessPoolExecutor(a.workers) as pool, path.with_suffix('.partial').open('w',newline='') as f:
        for r in pool.map(worker,jobs):
            s=r['seed']
            assert abs(r['turns_at_60']-base[s])<1e-8
            assert not r['floor_s'] or r['floor_s']>60
            for limit in [600,3600]:
                if (s,limit) in pilot:
                    old=pilot[s,limit]
                    assert (str(r['floor_s']) if r['floor_s'] and r['floor_s']<=limit else '')==old['floor_s']
                    if limit==3600 or old['floor_s']:
                        assert abs(r['turns']-float(old['turns']))<1.e-8
            if not allrows:
                w=csv.DictWriter(f,fieldnames=list(r))
                w.writeheader()
            allrows.append(r)
            w.writerow(r)
            f.flush()
            if len(allrows)%10==0:print('completed',len(allrows),round(time.monotonic()-started),flush=True)
    assert [r['seed'] for r in allrows]==sorted(base)
    path.with_suffix('.partial').replace(path)
    info=dict(workers=a.workers,elapsed_s=time.monotonic()-started,
              data=hashlib.sha256(path.read_bytes()).hexdigest(),
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              no_floor_by_s={i:sum(not r['floor_s'] or r['floor_s']>i for r in allrows)
                             for i in [60,120,300,600,900,1800,2700,3600]},
              maintained=sum(r['maintained'] for r in allrows),passes=sum(r['passed'] for r in allrows))
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':main()
