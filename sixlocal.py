"""Exploratory local search around the finger-specific merge.
Cohort A only. Candidate C is a follow-up after observing A and B controllers.
Screen 25 s on six drops, retain eight for 240 s screening on six other drops,
then freeze the winner. No adjustments using the individual block C drops.
"""
import json,itertools,argparse
import numpy as np
import sixscreen as sc
from sixselect import results,rank
import sixfine

def local_specs():
    base=(8,4,0,4,8)
    for i,j in itertools.product(range(-3,4),repeat=2):
        yield ('local',i,j,*base)
    for scale in (1,2):
        for w in itertools.product((8-scale,8),(4-scale,4,4+scale),(0,scale),(4-scale,4,4+scale),(8-scale,8)):
            yield ('local',0,0,*w)
    # Vary a single actuator group while retaining the other groups.
    for x in range(5):
        for t in range(9):
            q=list(base)
            q[x]=t
            yield ('local',0,0,*q)

def cycle(spec):
    if spec[0]!='local':return sixfine.cycle(spec)
    _,i,j,*w=spec
    p=sc.angles()
    target=p[(np.arange(48)//6).clip(max=6)].copy()
    ratio=np.repeat(w,[4,5,4,4,5])/8
    mix=(1-ratio)*p[4]+ratio*p[5]
    target[24+i:36+j]=mix
    if i>0:target[24:24+i]=p[3]
    if j<0:target[36+j:36]=p[6]
    return np.roll(target,6,axis=0)

def search(workers):
    seeds=sorted(int(r['seed']) for r in results('paired') if r['mode']=='baseline' and int(r['passed']))
    pools=[seeds[40:46],seeds[46:52]]
    specs=list(dict.fromkeys(local_specs()))
    print('screen',len(specs),pools,flush=True)
    sc.cycle=cycle
    sc.batch('sixlocal25',specs,workers,25,pools[0])
    short=sorted(results('sixlocal25'),key=rank)
    finalists=[tuple(json.loads(r['spec'])) for r in short[:8]]
    sc.batch('sixlocal240',finalists,workers,240,pools[1])
    winner=json.loads(min(results('sixlocal240'),key=rank)['spec'])
    info=dict(candidates=len(specs),pools=pools,finalists=finalists,winner=winner)
    (sc.OUT/'sixlocal.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=8)
    search(p.parse_args().workers)
