"""Repeated 8th-slot add-back experiment. Predefined matched subset:
first 32 ready seeds in ascending order of C. Compare full, hold,
thumb-only and four-finger-only. Do not tweak the remaining seven slots.
Recheck floor times and scores of the original branches. Summarize natural
wander every 600 s at a fixed phase, never resetting the physics state.
"""
import argparse,hashlib,csv,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from copy import copy
import numpy as np
import sixscreen as sc
from slot_probe import slot
from phase48 import net

def simulate(job):
    seed,mask,prefix,ref=job
    p=slot(mask)
    m,state,fr,k,cut,pre=sc.prefix(seed)
    assert prefix==hashlib.sha256(pre.tobytes()).hexdigest()
    d=copy(state)
    path=np.empty((720001,7))
    path[0]=d.qpos[22:]
    for j in range(0,180000,500):
        y=path[4*j+1:4*j+2001]
        sc.advance(m,d,fr,p[np.arange(j,j+500)%48],y)
        if y[:,2].min()<.116 and sc.metrics(y)[0]<len(y):break
    path=path[:4*j+2001]
    end,turns,u=sc.metrics(path)
    hit=end<len(path)
    assert hit or len(path)==720001
    if ref:
        assert hit==bool(ref['floor_s'])
        if hit:assert abs(end/200+cut/50-float(ref['floor_s']))<1.e-8
        else:assert abs(abs(turns)-float(ref['post_turns']))<1.e-7
    floors=end/200 if hit else ''
    min10=min([abs(net(u[i:i+2001])) for i in range(0,end-2000,2000)] or [0])
    item=dict(seed=seed,mask=mask,cut_s=cut/50,prefix_sha=prefix,floor_after=floors,
              cycles=(end-1)//192,post_turns=abs(turns),min10=min10,
              active=int(not hit and min10>=1))
    windows=[]
    # Probe the position just BEFORE the eighth slot. Discard last 2 s if
    # the pen hits the floor to avoid measuring its flight after escape.
    frames=np.arange(0,end-400 if hit else end-1,192)
    for j in range(6):
        ix=frames[(frames>=j*120000)&(frames<(j+1)*120000)]
        if not len(ix):continue
        delta=path[ix,:3]*1000-[-92.,4.,116.]
        axis=u[ix]
        err=np.linalg.norm(delta,axis=1)
        shift=np.abs((delta*axis).sum(axis=1))
        z=path[ix+24,2]*1000
        angle=np.degrees(np.arccos(np.clip(np.abs(axis@np.array([.47,-.87,-.13])/np.linalg.norm([.47,-.87,-.13])),0,1)))
        r=dict(seed=seed,mask=mask,minute=j*10,n=len(ix),z120=z.mean())
        for label,a in [('offset',err),('axial',shift),('angle',angle)]:
            r[label+'_mean']=a.mean()
            r[label+'_p99']=np.quantile(a,.99)
            r[label+'_max']=a.max()
            r[label+'_over15']=int(np.sum(a>15))
            r[label+'_over20']=int(np.sum(a>20))
        windows.append(r)
    sc.prefix.cache_clear()
    return item,windows

def write(name,rows):
    with (sc.OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        w.writerows(sorted(rows,key=lambda r:(r['seed'],r['mask'],r.get('minute',0))))

def main(workers):
    with (sc.OUT/'catch_check.csv').open() as f:
        ready={int(r['seed']):r['prefix_sha'] for r in csv.DictReader(f) if int(r['ready'])}
    with (sc.OUT/'hour78.csv').open() as f:
        refs={(int(r['seed']),31 if int(r['poses'])==8 else 0):r for r in csv.DictReader(f)}
    seeds=sorted(ready)[:32]
    jobs=[(s,mask,ready[s],refs.get((s,mask))) for s in seeds for mask in [16,15,0,31]]
    start=time.monotonic()
    rows=[];windows=[]
    with ProcessPoolExecutor(workers) as pool:
        for a in as_completed([pool.submit(simulate,j) for j in jobs]):
            r,sub=a.result()
            rows.append(r);windows.extend(sub)
            if len(rows)%4==0:
                print(len(rows),round(time.monotonic()-start),[(n,sum(d['active'] for d in rows if d['mask']==n),sum(d['mask']==n for d in rows)) for n in [0,31,16,15]],flush=True)
                write('slot_progress',rows)
    write('slot_long',rows)
    write('slot_windows',windows)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=12)
    main(ap.parse_args().workers)
