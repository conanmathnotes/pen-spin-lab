"""EP07. Paired post-catch control and disturbance experiments (CPU MuJoCo).
Run next to sixscreen.py in the lab. No asset/hand pose data are redistributed.
"""
from pathlib import Path
from copy import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import argparse, csv, json, time, sys
import numpy as np
import mujoco as mj
import sixscreen as sc
from phase48 import net

ROOT = Path("results/stability")
HZ = 200
FRESH = range(9142700,9142796)
# Anchored at the first full eighth pose after the ten-second mark.
CYCLE = 192
SLOTS = (8,1,2,3,4,5,6,7)
def sha(a):
    return sha256(a.tobytes()).hexdigest()
def initial(seed):
    m,d,fr,k,cut,pre = sc.prefix(seed)
    assert m.nu==44 and m.nq==29 and m.na==0 and m.nv==28
    assert m.opt.timestep==.005 and not np.any(d.ctrl[1::2])
    assert np.array_equal(m.actuator_trnid[:,0], np.repeat(np.arange(22),2))
    assert not np.any(m.actuator_ctrllimited) and not np.any(m.actuator_forcelimited)
    assert np.array_equal(m.actuator_gainprm[::2,0],-m.actuator_biasprm[::2,1])
    assert np.array_equal(m.actuator_gainprm[1::2,0],-m.actuator_biasprm[1::2,2])
    assert not np.any(m.jnt_stiffness) and np.all(m.actuator_gear[:,0]==1)
    assert not np.any(m.dof_damping[22:]) and not np.any(m.dof_armature[22:])
    end,_,u = sc.metrics(pre)
    t1,t2 = abs(net(u[:1001])),abs(net(u[-1001:]))
    ready = int(end==len(pre) and min(t1,t2)>=2)
    info = dict(seed=seed,cut_s=cut/50,phase=k,prefix_sha=sha(pre),early_floor=int(end<len(pre)),
                net_initial=t1,net_recent=t2,ready=ready)
    return m,d,fr,info

def score(path):
    end,turns,u = sc.metrics(path)
    hit = end<len(path)
    bins = [abs(net(u[i:i+2001])) for i in range(0,end-2000,2000)]
    least = min(bins,default=0.)
    return dict(floor_s=end/HZ if hit else '', net=abs(turns), w10=bins[0] if bins else '',
                min10=least, active=int(not hit and least>=1.), motion_sha=sha(path[:end]))

def follow(m,start,fr,seconds=60,offset=0):
    # Check the geometric floor condition on full 1 s chunks, then locate the first hit.
    d=copy(start)
    seq=sc.cycle(('normal',))[(np.arange(50*seconds)+offset)%48]
    path=np.empty((seconds*HZ+1,7))
    path[0]=d.qpos[22:]
    for j in range(seconds):
        seg=path[1+j*HZ:1+(j+1)*HZ]
        sc.advance(m,d,fr,seq[j*50:j*50+50],seg)
        if seg[:,2].min()<.116 and sc.metrics(seg)[0]<HZ:
            return path[:1+(j+1)*HZ]
    return path

def set_gain(m,g0,b0,p,d):
    for sl,coeff,fac in [(slice(None,None,2),1,p),(slice(1,None,2),2,d)]:
        m.actuator_gainprm[sl,0]=g0[sl]*fac
        m.actuator_biasprm[sl,coeff]=b0[sl,coeff]*fac

def gain_experiment(seed):
    m,start,fr,info=initial(seed)
    results=[]
    if info["ready"]:
        g0=m.actuator_gainprm[:,0].copy()
        b0=m.actuator_biasprm.copy()
        factors=(.5,.8,.9,.95,.98,1.02,1.05,1.1,1.2,1.5)
        grid=[(1.,1.)]+[(p,1.) for p in factors]+[(1.,v) for v in factors]
        grid+=[(p,p) for p in (.8,.9,.95,1.05,1.1,1.2)]
        for p,v in grid:
            set_gain(m,g0,b0,p,v)
            a=follow(m,start,fr)
            obs=score(a)
            results.append(dict(seed=seed,kp=p,kd=v,**obs))
        set_gain(m,g0,b0,1,1)
        assert np.array_equal(m.actuator_biasprm,b0)
        assert np.array_equal(m.actuator_gainprm[:,0],g0)
        replay=score(follow(m,start,fr))
        assert all(results[0][k]==v for k,v in replay.items())
    sc.prefix.cache_clear()
    return dict(cohort=[info],gains=results)

def write(path,rows):
    if not rows:raise ValueError(path)
    with path.open('w',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)

def batch(tag,fun,jobs,workers):
    ROOT.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    entries={}
    with ProcessPoolExecutor(workers) as pool:
        fs={pool.submit(fun,job):i for i,job in enumerate(jobs)}
        for a in as_completed(fs):
            entries[fs[a]]=a.result()
            if len(entries)%8==0 or len(entries)==len(jobs):
                print(tag,len(entries),len(jobs),round(time.monotonic()-t,1),flush=True)
    hashes={}
    for key in entries[0]:
        rows=[r for i in range(len(jobs)) for r in entries[i][key]]
        dst=ROOT/(key+'.csv')
        write(dst,rows)
        hashes[dst.name]=sha256(dst.read_bytes()).hexdigest()
        print(key,len(rows),hashes[dst.name])
    meta=dict(tag=tag,workers=workers,elapsed_s=time.monotonic()-t,jobs=len(jobs),
              mujoco=mj.__version__,numpy=np.__version__,python=sys.version.split()[0],
              sha256=hashes,code={p:sha256(Path(p).read_bytes()).hexdigest()
               for p in sorted(set([sys.argv[0],'stability.py','sixscreen.py','phase48.py','paired.py']))})
    (ROOT/(tag+'.json')).write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=20)
    args=parser.parse_args()
    batch('gain_run',gain_experiment,list(FRESH),args.workers)
