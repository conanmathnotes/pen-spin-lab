"""Exploratory six-target search. No upstream targets are redistributed.

Use the first six successful pilot seeds from cohort A. Cache each pre-switch
MuJoCo state; only screen at short horizons. Use a fresh cohort and the
unaltered evaluator for all confirmation trials. IDs are zero-based.
"""
from pathlib import Path
from itertools import combinations,product
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from copy import copy
import numpy as np
import csv, json, argparse, time, hashlib
import mujoco,paired
from phase48 import library,digest,net
ROOT=Path('unitree')
OUT=Path('results')
TRAIN=tuple(range(845230,845236))
FIRST=7

@lru_cache(None)
def assets():
    paired.verify(ROOT)
    play,loops,keys=library(ROOT)
    return play,loops,keys,loops[0][::6],paired.evaluator(ROOT)

def angles():return assets()[3]
def six_schedules():
    # In the eight slots [0,...,7], replace two targets by any retained target.
    for a,b in combinations(range(8),2):
        keep=[i for i in range(8) if i not in (a,b)]
        for i,j in product(keep,repeat=2):
            yield ('replace',a,b,i,j)
        # Also remove their time slots, or time-stretch the six that remain.
        for w in (6,8):yield ('omit',a,b,w)
    # Merge two disjoint neighboring pairs with convex combinations.
    for a,b in combinations(range(8),2):
        if (b-a)%8 in (1,7):continue
        for i,j in product((0,1,2,3,4),repeat=2):
            if i in (0,4) and j in (0,4):continue
            yield ('merge',a,b,i,j)

def cycle(spec):
    p=angles()
    mode,*q=spec
    if mode=='omit':
        a,b,width=q
        return np.repeat(p[[i for i in [7,0,1,2,3,4,5,6] if i not in (a,b)]],width,axis=0)
    items=p.copy()
    if mode=='replace':
        a,b,i,j=q
        items[a],items[b]=p[i],p[j]
    elif mode=='merge':
        a,b,i,j=q
        for left,weight in [(a,i),(b,j)]:
            right=(left+1)%8
            items[left]=items[right]=((4-weight)*p[left]+weight*p[right])/4
    elif mode=='seven':items[7]=p[6]
    elif mode=='normal':pass
    else:raise ValueError(spec)
    return np.repeat(np.roll(items,1,axis=0),6,axis=0)

def advance(m,d,fr,cmd,pos):
    static,dynamic,speed=fr
    diff=static-dynamic
    step=mujoco.mj_step
    for i,target in enumerate(cmd):
        d.ctrl[::2]=target
        for sub in range(4):
            m.dof_frictionloss[:22]=dynamic+diff*np.exp(-((d.qvel[:22]/speed)**2))
            step(m,d)
            pos[4*i+sub]=d.qpos[22:]
        if d.warning.number.any():raise RuntimeError('solver warning')

@lru_cache(None)
def prefix(seed):
    play,loops,keys,_,ev=assets()
    m,d,fr=paired.scene(ROOT)
    m.dof_frictionloss[:22]=fr[0]
    eye=ev.drop(m,d,seed)
    k=keys[digest(play(eye)[1])]
    cut=500+(42-k-500)%48
    intro=loops[k][np.arange(cut)%48]
    path=np.empty((cut*4+1,7))
    path[0]=d.qpos[22:]
    advance(m,d,fr,intro,path[1:])
    assert abs(d.time-cut/50)<1e-7
    return m,d,fr,k,cut,path

def trace(seed,target,ticks):
    m,start,fr,k,cut,pre=prefix(seed)
    d=copy(start)
    path=np.empty((ticks*4+1,7))
    path[0]=d.qpos[22:]
    advance(m,d,fr,target[np.arange(ticks)%len(target)],path[1:])
    return path

def metrics(path):
    u=assets()[-1].axis(path[:,3:])
    z=u[:,2]
    bottom=path[:,2]-.008*np.sqrt(np.maximum(0,1-z*z))-.115*abs(z)
    floor=np.flatnonzero(bottom<=0)
    end=int(floor[0]) if len(floor) else len(u)
    return end,net(u[:end]),u

def verify_prefix():
    with (OUT/'paired.csv').open() as f:
        refs=[r for r in csv.DictReader(f) if int(r['seed']) in TRAIN and r['mode']=='baseline']
    with (OUT/'omit.csv').open() as f:
        refs.extend(r for r in csv.DictReader(f) if int(r['seed']) in TRAIN and r['mode']=='extend' and int(r['pose'])==7)
    assert len(refs)==12
    for r in refs:
        s=int(r['seed'])
        m,d,fr,k,cut,pre=prefix(s)
        path=trace(s,cycle(('normal' if r['mode']=='baseline' else 'seven',)),3000-cut)
        end,turns,u=metrics(np.vstack((pre[:-1],path)))
        assert end==12001 and abs(abs(turns)-float(r['turns']))<1e-9,(r['seed'],turns,r['turns'])
    print('cached initial state: 12 checks passed',flush=True)

def test_one(s,p,horizon):
    # Stop screening only on a geometric hit, not on poor scores.
    m,start,fr,k,cut,pre=prefix(s)
    d=copy(start)
    path=np.empty((horizon*200+1,7))
    path[0]=d.qpos[22:]
    for j in range(horizon):
        advance(m,d,fr,p[(j*50+np.arange(50))%len(p)],path[1+j*200:1+(j+1)*200])
        if np.min(path[1+j*200:1+(j+1)*200,2])<.116:
            end,count,u=metrics(path[:1+(j+1)*200])
            if end<len(u):return 0,end/200,abs(count),0.
    end,count,u=metrics(path)
    tail=abs(net(u[-801:]))
    return int(end==len(u) and tail>=1.2 and abs(count)>=horizon*.28),horizon,abs(count),tail

def screen(job):
    spec,horizon,seeds=job
    p=cycle(spec)
    assert len(np.unique(p,axis=0))==6,spec
    shots=[test_one(s,p,horizon) for s in seeds]
    return dict(spec=json.dumps(spec,separators=(',',':')),n=len(shots),horizon=horizon,
                kept=sum(u[0] for u in shots),floor_free=sum(u[1]==horizon for u in shots),
                avg_turns=float(np.mean([u[2] for u in shots])),
                shots=json.dumps(shots,separators=(',',':')))

def batch(name,specs,workers,horizon,seeds=TRAIN):
    path=OUT/(name+'.csv')
    rows=[]
    t=time.monotonic()
    with ProcessPoolExecutor(workers) as pool,path.with_suffix('.partial').open('w',newline='') as f:
        for r in pool.map(screen,[(s,horizon,seeds) for s in specs],chunksize=2):
            if not rows:
                w=csv.DictWriter(f,fieldnames=list(r))
                w.writeheader()
            w.writerow(r)
            f.flush()
            rows.append(r)
            if len(rows)%250==0:
                print(name,len(rows),round(time.monotonic()-t,1),max(i['kept'] for i in rows),flush=True)
    path.with_suffix('.partial').replace(path)
    print('best',[(r['spec'],r['kept'],round(r['avg_turns'],2)) for r in sorted(rows,
          key=lambda r:(-r['kept'],-r['avg_turns']))[:8]],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    verify_prefix()
    specs=list(six_schedules())
    assert len(specs)==1484
    batch('sixscreen',specs,a.workers,6)
