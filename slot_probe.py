"""A causal 120 ms intervention from identical ready states.
Only the five groups of targets at the eighth slot change. Normal impulses
are positive magnitudes (mN s). We sum at each substep using the actual
pen contacts, excluding the ground and self-contact. Original states used
once per intervention. Output pose features are sampled at slot boundaries.
"""
from copy import copy
import hashlib, csv, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco, sixscreen as sc
from phase48 import net
NAMES=['palm','index','little','middle','ring','thumb']
GROUP=np.repeat(np.arange(5),[4,5,4,4,5])

def slot(mask):
    base=sc.cycle(('seven',))
    change=((mask>>GROUP)&1).astype(bool)
    base[:6,change]=sc.angles()[7,change]
    return base

def project(q):
    u=sc.assets()[-1].axis(q[3:])
    sign=1 if u[1]<0 else -1
    return [*list(1000*q[:3]),*list(sign*u)]

def trial(seed):
    m,start,fr,k,cut,pre=sc.prefix(seed)
    assert len(pre)==cut*4+1
    groups=np.array([-1,0,*list(GROUP+1),-1])
    assert m.nbody==25 and all(f'right_{NAMES[groups[i]]}_' in m.body(i).name for i in range(2,24))
    last=m.nbody-1
    static,dyn,v=fr
    diff=static-dyn
    result=[]
    for mask in [0,31,1,2,4,8,16,30,29,27,23,15]:
        d=copy(start)
        p=slot(mask)
        if mask==31:assert np.array_equal(p,sc.cycle(('normal',)))
        path=np.empty((193,7));path[0]=d.qpos[22:]
        force=np.empty(6)
        row=dict(seed=seed,mask=mask,phase=k,prefix=hashlib.sha256(pre.tobytes()).hexdigest())
        for ot,x in zip(('x','y','z','a','b','c'),project(path[0])):row[ot+'0']=x
        for chunk in range(8):
            load=np.zeros(6)
            for ix in range(24):
                step=24*chunk+ix
                if ix%4==0:d.ctrl[::2]=p[step//4]
                m.dof_frictionloss[:22]=dyn+diff*np.exp(-((d.qvel[:22]/v)**2))
                mujoco.mj_step(m,d)
                if d.warning.number.any():raise RuntimeError('warning')
                path[step+1]=d.qpos[22:]
                if chunk<2 and mask in (0,31):
                    for j in range(d.ncon):
                        a,b=m.geom_bodyid[d.contact[j].geom]
                        if b==last:a,b=b,a
                        if a!=last or b==0:continue
                        mujoco.mj_contactForce(m,d,j,force)
                        load[groups[b]]+=force[0]*m.opt.timestep*1000
            if chunk<2 and mask in (0,31):
                for finger,mag in zip(NAMES,load):row[finger+str(chunk)]=mag
            if chunk in (0,1,3,7):
                for ot,x in zip(('x','y','z','a','b','c'),project(path[step+1])):
                    row[ot+str(chunk+1)]=x
        end,turn,u=sc.metrics(path)
        row.update(turn=turn,hit=int(end<len(path)),first_ms=5*end if end<len(path) else '')
        result.append(row)
    sc.prefix.cache_clear()
    return result
def run(workers):
    with (sc.OUT/'catch_check.csv').open() as f:
        ready={int(r['seed']):r['prefix_sha'] for r in csv.DictReader(f) if int(r['ready'])}
    with ProcessPoolExecutor(workers) as pool:rows=[r for g in pool.map(trial,sorted(ready)) for r in g]
    assert all(ready[r['seed']]==r['prefix'] for r in rows)
    with (sc.OUT/'slot_probe.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    get=lambda mask,k: np.array([r[k] for r in rows if r['mask']==mask])
    for mask in [0,31]:
        for chunk in range(2):
            print(mask,chunk,[(name,round(get(mask,name+str(chunk)).mean(),3),sum(get(mask,name+str(chunk))>0)) for name in NAMES])
    for mask in [31,1,2,4,8,16,30,29,27,23,15]:
        print(mask,'vs hold, mean xyz differences mm, then median displacement mm')
        for time in (1,2,8):
            delta=np.stack([get(mask,col+str(time))-get(0,col+str(time)) for col in 'xyz'],1)
            print(time,np.round(delta.mean(0),3),round(np.median(np.linalg.norm(delta,axis=1)),4))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    run(p.parse_args().workers)
