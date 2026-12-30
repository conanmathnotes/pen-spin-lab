"""Six distinct targets only. Perturb one joint at a time around B.
Search includes two intermediate stages and hour-scale discovery, all on A.
Delta is in centiradians. Pose and joint numbers in specs start at zero.
"""
import argparse,csv,json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from copy import copy
import numpy as np
import sixscreen as sc, sixfine
from phase48 import net
OUT=Path('results')
B=('fingers',4,2,1,0,1,2)

def cycle(spec):
    loop=sixfine.cycle(B)
    # Slot order at the cut: 7,1,2,3,4,5+6,5+6,7 (one-based).
    tags=np.repeat([5,0,1,2,3,4,4,5],6)
    for pose,joint,delta in spec:
        loop[tags==pose,joint]+=delta/100
    assert loop.shape==(48,22) and len(np.unique(loop,axis=0))==6
    return loop

def candidate_list():
    yield []
    for i in (4,5,3,0,1,2):
        for j in range(22):
            for x in (-5,5):
                yield [[i,j,x]]
    for i in (4,5):
        for j in range(22):
            for x in (-12,12):
                yield [[i,j,x]]

def run_one(job):
    idx,spec,s,h=job
    p=cycle(spec)
    m,start,fr,phase,cut,pre=sc.prefix(s)
    d=copy(start)
    buf=np.empty((h*200+1,7))
    buf[0]=d.qpos[22:]
    for j in range(0,h,10):
        a,b=j*50,min(h,j+10)*50
        y=buf[4*a+1:4*b+1]
        sc.advance(m,d,fr,p[np.arange(a,b)%48],y)
        if y[:,2].min()<.116 and sc.metrics(y)[0]<len(y):break
    end,turns,u=sc.metrics(buf[:4*b+1])
    hit=end<len(u)
    t=end/200 if hit else h
    w=u[:end]
    low=min([abs(net(w[i:i+2001])) for i in range(0,len(w)-2000,2000)] or [0.])
    # Same point in the cycle every 960 ms. Reference is approximate and used only for ranking.
    xy=1000*buf[:end:192,:2]
    err=np.linalg.norm(xy-[-92,4],axis=1)
    return dict(id=idx,spec=json.dumps(spec,separators=(',',':')),seed=s,h=h,t=t,hit=int(hit),
                turns=abs(turns),min10=low,ok=int(not hit and low>=1),
                meanerr=float(err.mean()),p95=float(np.quantile(err,.95)),
                maxerr=float(err.max()),xy_sd=float(np.linalg.norm(xy.std(axis=0))))

def batch(pool,stem,cands,seeds,h):
    path=OUT/(stem+'.csv')
    t=time.monotonic()
    rows=[]
    with path.with_suffix('.partial').open('w',newline='') as f:
        futures=[pool.submit(run_one,(idx,v,s,h)) for idx,v in cands for s in seeds]
        for task in as_completed(futures):
            r=task.result()
            if not rows:
                w=csv.DictWriter(f,fieldnames=list(r));w.writeheader()
            w.writerow(r);f.flush();rows.append(r)
            if len(rows)%100==0 or h>=3600:
                print(stem,len(rows),len(futures),round(time.monotonic()-t),r['id'],r['seed'],r['t'],r['ok'],flush=True)
    rows.sort(key=lambda r:(r['id'],r['seed']))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    def score(k):
        g=[r for r in rows if r['id']==k]
        return (-sum(r['ok'] for r in g),-sum(r['t'] for r in g),
                sum(r['p95']+.6*r['xy_sd'] for r in g),k)
    order=sorted(cands,key=lambda z:score(z[0]))
    print('top',stem,[(k,a,score(k)) for k,a in order[:7]],flush=True)
    return order
def main(workers):
    with (OUT/'paired.csv').open() as f:
        seeds=sorted(int(r['seed']) for r in csv.DictReader(f) if r['mode']=='baseline' and int(r['passed']))
    pools=[seeds[52:55],seeds[55:59],seeds[59:63]]
    assert all(len(g)==n for g,n in zip(pools,[3,4,4]))
    print(pools,flush=True)
    with ProcessPoolExecutor(workers) as pool:
        a=batch(pool,'tune40',list(enumerate(candidate_list())),pools[0],40)
        b=batch(pool,'tune240',a[:36],pools[1],240)
        c=batch(pool,'tune3600',b[:8],pools[2],3600)
    result=dict(pools=pools,ordered=c,chosen=c[0],loop_sha=hashlib.sha256(cycle(c[0][1]).tobytes()).hexdigest())
    print(result,flush=True)
    (OUT/'tune.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=20)
    main(p.parse_args().workers)
