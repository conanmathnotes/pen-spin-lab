"""Initial search for exactly five distinct joint-target vectors.
All layouts are specified relative to the known six-pose tables. 0-based
row and joint numbers. All timings are integers in 20 ms control ticks.
"""
from pathlib import Path
from itertools import combinations,product
from copy import copy
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import argparse,time,csv,json,hashlib
import numpy as np
import sixscreen as sc
from phase48 import net
from tune_six import cycle as make6,OUT
COUNTS=[4,5,4,4,5]
LABEL=np.repeat([5,0,1,2,3,4,4,5],6)
def pack(x):return json.dumps(x,separators=(',',':'))
def sha(x):return hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()
@lru_cache(None)
def original(base):
    v=[] if base=='B' else json.loads((OUT/({'E':'refine','D':'evo'}[base]+'.json')).read_text())['chosen'][1]
    p=make6(v)
    a=p[[6,12,18,24,30,0]]
    assert np.array_equal(p,a[LABEL])
    return a
def unpack(spec):
    base,merges,lengths,phase,edits=spec
    p=original(base).copy()
    for i,j,w in merges:
        r=np.repeat(w,COUNTS)/8
        p[i]=(1-r)*p[i]+r*p[j]
        p=np.delete(p,j,axis=0)
    for i,j,q in edits:p[i,j]+=q/100
    n=len(p)
    assert 1<=n<=6 and sum(k for k,t in lengths)==48
    idx=np.roll(np.repeat([t for k,t in lengths],[k for k,t in lengths]),phase)
    assert sorted(set(idx))==list(range(n)) and len(np.unique(p,axis=0))==n
    return p,idx
def cycle(spec):
    p,idx=unpack(spec)
    return p[idx]
def compact(labels):
    a=[]
    for t in labels:
        if a and a[-1][1]==int(t):a[-1][0]+=1
        else:a.append([1,int(t)])
    return a
def merge(parent,i,j,w):
    base,old,widths,ph,changes=parent
    assert i<j and not changes
    ids=np.repeat([t for k,t in widths],[k for k,t in widths])
    ids[ids==j]=i
    ids[ids>j]-=1
    return [base,old+[[i,j,list(w)]],compact(ids),ph,[]]
def six(base):return [base,[],compact(LABEL),0,[]]
def candidates(bases):
    for base in bases:
        for i,j in combinations(range(6),2):
            for w in product((0,4,8),repeat=5):yield merge(six(base),i,j,w)

def training():
    with (OUT/'paired.csv').open() as f:
        return sorted(int(r['seed']) for r in csv.DictReader(f) if r['mode']=='baseline' and int(r['passed']))

def measure(p,seed,h,detail=False):
    m,start,fr,k,cut,pre=sc.prefix(seed)
    d=copy(start)
    q=np.empty((200*h+1,7))
    q[0]=d.qpos[22:]
    step=min(10,h)
    for j in range(0,h,step):
        b=min(j+step,h)
        block=q[200*j+1:200*b+1]
        sc.advance(m,d,fr,p[np.arange(50*j,b*50)%48],block)
        if block[:,2].min()<.116 and sc.metrics(block)[0]<len(block):break
    end,n,u=sc.metrics(q[:b*200+1])
    hit=end<len(u)
    t=end/200 if hit else h
    w=u[:end]
    last=abs(net(w[-min(len(w),800+1):]))
    low=min([abs(net(w[i:i+2001])) for i in range(0,end-2000,2000)] or [0.])
    xy=1000*q[:end:192,:2]
    offset=np.linalg.norm(xy-[-92,4],axis=1)
    jitter=np.linalg.norm(xy.std(axis=0))
    p95=float(np.quantile(offset,.95)) if detail else float(max(offset))
    active=(low>=1 if h>=10 else last>=.27*min(4,h) and abs(n)>=h*.28)
    score=[int(not hit and active),float(t),round(abs(n),9),round(last,8),round(low,8),
           round(float(jitter),5),round(p95,5),int(hit)]
    return score
def run(job):
    ident,spec,seeds,h=job
    p=cycle(spec)
    scores=[measure(p,s,h,h>=10) for s in seeds]
    return [ident,spec,seeds,h,scores]
def rate(row):
    i,spec,seeds,h,g=row
    return (-sum(r[0] for r in g),-sum(r[1] for r in g),
            -sum(min(h*.48,r[2]) for r in g) if h<10 and not all(r[0] for r in g) else 0,
            sum(1.25*r[5]+.5*r[6] for r in g),i)
def save(stream,rows):
    for r in rows:stream.write(pack(r)+'\n')
    stream.flush()
def batch(pool,name,items,seeds,h,ch=1,worker=run):
    jobs=[(i,v,seeds,h) for i,v in items]
    rows=[];t=time.monotonic()
    path=OUT/(name+'.jsonl')
    with path.with_suffix('.part').open('w') as f:
        for r in pool.map(worker,jobs,chunksize=ch):
            save(f,[r]);rows.append(r)
            if len(rows)%1000==0:print(name,len(rows),round(time.monotonic()-t,1),flush=True)
    path.with_suffix('.part').replace(path)
    a=sorted(rows,key=rate)
    print(name,len(rows),round(time.monotonic()-t,1),'any',sum(-rate(r)[0]>0 for r in rows),
          'all',sum(-rate(r)[0]==len(seeds) for r in rows),'top',[(r[0],r[1][0],r[1][1][0][:2],rate(r)[:3]) for r in a[:6]],flush=True)
    return a
def main(workers):
    seeds=training()
    with ProcessPoolExecutor(workers) as pool:
        short=batch(pool,'five_merge',enumerate(candidates('EBD')),seeds[:2],4,6)
        unique={}
        for r in short:
            v=r[1];key=tuple([v[0]]+v[1][0][:2])
            if sum(s[0] for s in r[4]):
                unique.setdefault(key,[]).append((r[0],v))
        top=[item for rr in unique.values() for item in rr[:12]]
        if len(top)<48:
            top=list({i:spec for i,spec in top+[(r[0],r[1]) for r in short[:48]]}.items())
        long=batch(pool,'five_merge15',top,seeds[2:5],15)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=20)
    main(ap.parse_args().workers)
