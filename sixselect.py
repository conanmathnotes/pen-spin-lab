"""Select ONE improved six-target schedule using only seed block A.
Cohort C (1034200...) is not read here. Keep all screening scores and ranks.
Stage 1: 6/6 in the 6 s screening set of sixfine, plus the two predeclared
          scalar-merge candidates as references.
Stage 2: 12 different A drops for 24 s after the switch.
Stage 3: top four by retention and then floor-free time on 10 more A drops
          over 180 s after the switch. Break ties by cumulative floor-free
          time, then previous rank. Use the winner unchanged for cohort C.
"""
from pathlib import Path
import json,csv,argparse,hashlib
import numpy as np
import sixscreen as sc
import sixfine
from sixvalidate import PRIMARY,SECONDARY

def results(name):
    with (sc.OUT/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def rank(row):
    runs=json.loads(row['shots'])
    return -int(row['kept']),-sum(v[1] for v in runs)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    sc.cycle=sixfine.cycle
    seeds=sorted(int(r['seed']) for r in results('paired') if r['mode']=='baseline' and int(r['passed']))
    assert tuple(seeds[:6])==sc.TRAIN
    pools=[seeds[6:18],seeds[18:28]]
    specs=[PRIMARY,SECONDARY]+[tuple(json.loads(r['spec'])) for r in results('sixfine') if int(r['kept'])==6]
    unique={}
    for spec in specs:unique.setdefault(sc.cycle(spec).tobytes(),spec)
    specs=list(unique.values())
    print('shortlist',len(specs),pools,flush=True)
    sc.batch('six24',specs,args.workers,24,pools[0])
    first=sorted(results('six24'),key=rank)
    finalists=[tuple(json.loads(r['spec'])) for r in first[:4]]
    sc.batch('six180',finalists,args.workers,180,pools[1])
    last=sorted(results('six180'),key=rank)
    info=dict(pools=pools,candidates=len(specs),finalists=finalists,winner=json.loads(last[0]['spec']),
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    print(info,flush=True)
    (sc.OUT/'sixselect.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':main()
