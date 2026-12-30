"""Optimize movement repeatability without selecting on the confirmation set.
The first stage adjusts hold times, while later stages focus on target angles.
Inputs and failures are preserved. Rows use the five_family format.
"""
from five_family import *
from five_evolve import read,mutate,fitness
def score(r):
    i,v,seeds,h,ss=r
    vals=[]
    for ok,t,n,last,low,sd,p95,hit in ss:
        f=min(1.,t/h,n/(.49*h))
        stable=(ok and n>.395*h and last>1.25)
        if not stable:f*=.86
        vals.append(f*(1-.024*min(sd,15)-.006*min(p95,40)))
    return (-.55*min(vals)-.45*sum(vals)/len(vals),-sum(x[1] for x in ss),i)
def short(job):
    i,v,seeds,h=job
    p=cycle(v)
    shots=[]
    for seed in seeds:
        m,start,fr,k,cut,pre=sc.prefix(seed)
        d=copy(start);buf=np.empty((200*h+1,7));buf[0]=d.qpos[22:]
        for j in range(0,h,4):
            b=min(h,j+4)
            block=buf[200*j+1:200*b+1]
            sc.advance(m,d,fr,p[np.arange(j*50,b*50)%48],block)
            if block[:,2].min()<.116 and sc.metrics(block)[0]<len(block):break
        end,count,u=sc.metrics(buf[:200*b+1])
        hit=end<len(u)
        t=end/200 if hit else h
        w=u[:end]
        ncy=(end-1)//192
        # Sample midpoint and rod direction once per original slot.
        # Compare the pen, independent of its end labels or axial spin.
        centers=buf[:ncy*192:24,:3].reshape((-1,8,3))*1000
        axes=w[:ncy*192:24].reshape((-1,8,3))
        if ncy>=3:
            # Exclude the transient first cycle. A lever of 45 mm penalizes tilt and phase jitter.
            centers=centers[1:]
            axes=axes[1:]
            axes=axes*np.where((axes*axes[:1]).sum(-1,keepdims=True)<0,-1,1)
            residual=(np.sum((centers-centers.mean(axis=0))**2,axis=-1)
                      +45**2*np.sum((axes-axes.mean(axis=0))**2,axis=-1))**.5
            sd=float(residual.mean());p95=float(np.quantile(residual,.95))
        else:sd,p95=16.,40.
        low=min([abs(net(w[a:a+2001])) for a in range(0,end-2000,2000)] or [0.])
        tail=abs(net(w[-801:]))
        ok=not hit and (low>=1 if h>=10 else abs(count)>.28*h and tail>=1.08)
        shots.append([int(ok),t,round(abs(count),8),round(tail,8),round(low,8),round(sd,5),round(p95,5),int(hit)])
    return [i,v,seeds,h,shots]

def varied_child(rng,parent,stage):
    v=mutate(rng,parent,2 if rng.random()<(0.6 if stage==0 else .9) else 1)
    if rng.random()<.4:
        genes={(i,j):x for i,j,x in v[4]}
        n=6-len(v[1])
        i=int(rng.integers(n))
        if rng.random()<.25:i=v[1][-1][0]
        j=int(rng.integers(22))
        size=int(rng.choice([-1,1]))*int(rng.choice([1,2,3,5,8,10,15,20] if stage==0 else [1,2,3,4,6,8,12]))
        genes[i,j]=int(np.clip(genes.get((i,j),0)+size,-60,60))
        v[4]=[[a,b,q] for (a,b),q in sorted(genes.items()) if q]
    return v

def polish(pool,parents,name,config,rand,offset):
    rng=np.random.default_rng(rand)
    train=training()
    start=time.monotonic()
    out=OUT/(name+'.jsonl')
    keep=[]
    with out.with_suffix('.part').open('w') as f:
        for g,(steps,size,count,stage) in enumerate(config):
            seeds=[train[(offset+g*2+i)%86] for i in range(count)]
            pop=parents.copy()
            cache={pack(u) for u in pop}
            while len(pop)<size:
                parent=parents[int(rng.random()**1.5*len(parents))]
                v=varied_child(rng,parent,stage)
                if pack(v) not in cache:
                    cache.add(pack(v));pop.append(v)
            rows=list(pool.map(short,[(g*1000+i,v,seeds,steps) for i,v in enumerate(pop)]))
            save(f,rows)
            rank=sorted(rows,key=score)
            parents=[r[1] for r in rank[:10]]
            for r in rank[:2]:
                if r[1] not in keep:keep.append(r[1])
            b=rank[0]
            print(name,g,round(time.monotonic()-start),steps,'complete',sum(-fitness(r)[0]==count for r in rows),
                  b[0],round(-score(b)[0],4),str(b[1][0:2]),[r[1] for r in b[-1]],flush=True)
    out.with_suffix('.part').replace(out)
    finalists=parents.copy()
    for v in keep[::-1]:
        if v not in finalists:finalists.append(v)
    record=dict(rand=rand,config=config,offset=offset,final=finalists)
    (OUT/(name+'.json')).write_text(json.dumps(record,indent=2)+'\n')
    return finalists

def trial(pool,name,vs,offset=86,first=60,second=240):
    seeds=training()
    a=batch(pool,name+'_s',enumerate(vs[:28]),seeds[offset:offset+4],first)
    b=batch(pool,name+'_m',[(r[0],r[1]) for r in a[:10]],seeds[offset+4:offset+8],second)
    c=batch(pool,name+'_h',[(r[0],r[1]) for r in b[:5]],seeds[offset+8:offset+12],3600)
    r=c[0]
    record=dict(ordered=[x[0] for x in c],winner=r[0],spec=r[1],loop_sha=sha(cycle(r[1])),
                targets=len(unpack(r[1])[0]),success=[s for s,v in zip(r[2],r[-1]) if v[0]])
    (OUT/(name+'_choice.json')).write_text(json.dumps(record,indent=2)+'\n')
    print('choice',name,r[0],record['success'],'best',max(x[1] for row in c for x in row[4]),flush=True)
def main(workers):
    initial=json.loads((OUT/'five_evolve.json').read_text())['final']
    seeds=training()
    with ProcessPoolExecutor(workers) as pool:
        a=batch(pool,'five_first60',enumerate(initial),seeds[62:66],60)
        ranked=[r[1] for r in a]
        b=batch(pool,'five_firsth',[(r[0],r[1]) for r in a[:6]],seeds[66:69],3600)
        edits=polish(pool,ranked[:16],'five_polish',[(10,156,2,0)]*10+[(16,128,2,0)]*8+[(26,112,2,1)]*8,318726,23)
        trial(pool,'five_polish',edits)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=20)
    main(ap.parse_args().workers)
