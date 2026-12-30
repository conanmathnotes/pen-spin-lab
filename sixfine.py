"""Second-stage, finite six-target families. Fit on cohort A only.
Convert two poses of the existing seven to one hybrid posture, choosing
per finger from the first target, mean target or second target. Alternatively,
split the removed time between neighbors. All mixes are in angle space.
"""
import itertools,csv,json,argparse
from pathlib import Path
import numpy as np
import sixscreen as sc
original_cycle=sc.cycle
FINGERS=('index','little','middle','ring','thumb')
def fine_specs():
    for left in [3,2,1,4,0,5,6]:
        for weights in itertools.product([0,1,2],repeat=5):
            yield ('fingers',left,*weights)
    for remove in range(7):
        for ticks in range(1,12 if remove==6 else 6):
            yield ('split',remove,ticks)
    # Also shift a merged pair's two outer transitions by at most 3 ticks.
    for a in [3,2,1,4,0,5,6]:
        for w in [0,1,2,3,4]:
            for i,j in itertools.product([-3,-2,-1,0,1,2,3],repeat=2):
                if i==j==0:continue
                yield ('shift',a,w,i,j)

def cycle(spec):
    name,*args=spec
    if name not in ('fingers','split','shift'):return original_cycle(spec)
    p=sc.angles()
    ids=(np.arange(48)//6).clip(max=6)
    seq=p[ids].copy()
    if name=='split':
        a,t=args
        slots=np.flatnonzero(ids==a)
        seq[slots[:t]]=p[(a-1)%7]
        seq[slots[t:]]=p[(a+1)%7]
    else:
        first=args[0]
        second=(first+1)%7
        if name=='fingers':
            ratio=np.repeat(args[1:],[4,5,4,4,5])/2
            i=j=0
        else:
            ratio=args[1]/4
            i,j=args[2:]
        merged=(1-ratio)*p[first]+ratio*p[second]
        left=first*6
        right=left+(18 if 6 in (first,second) else 12)
        # A shifted boundary either borrows slots or gives them back.
        seq[np.arange(left+i,right+j)%48]=merged
        if i>0:seq[np.arange(left,left+i)%48]=p[(first-1)%7]
        if j<0:seq[np.arange(right+j,right)%48]=p[(second+1)%7]
    return np.roll(seq,6,axis=0)

def run():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=9)
    a=p.parse_args()
    m=sc.prefix(sc.TRAIN[0])[0]
    assert all(f'right_{name}_' in m.joint(i).name for i,name in enumerate(np.repeat(FINGERS,[4,5,4,4,5])))
    sc.cycle=cycle
    unique={}
    for spec in fine_specs():
        c=cycle(spec)
        assert len(np.unique(c,axis=0))==6,spec
        unique.setdefault(c.tobytes(),spec)
    print('unique',len(unique),flush=True)
    sc.batch('sixfine',list(unique.values()),a.workers,6)
if __name__=='__main__':run()
