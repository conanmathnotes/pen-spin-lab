"""Evolution of five (or fewer) distinct targets. The total period stays 48 ticks.
The objective compares the state of the pen at the beginning of each cycle.
The test phase is never used in ranking. All training is on cohort A.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import argparse,time,json,math
from five_family import OUT,pack,cycle,measure,training,save,run,unpack,merge,compact,sha
def read(stem):
    with (OUT/(stem+'.jsonl')).open() as f:return list(map(json.loads,f))
def fitness(r):
    i,v,seeds,h,shots=r
    success=0;flat=[]
    for ok,t,n,last,low,sd,p95,hit in shots:
        # Preserve the half-turn/traversal regime in the search. Hour
        # validation below uses the historical 10 s scoring rule unchanged.
        good=not hit and n>=.39*h and last>=.325*min(h,4) and (h<10 or low>=1)
        success+=good
        progress=min(n/.50,h,t)
        qual=.98*sd+.48*min(50,p95)+10*max(0.,.49-n/h)
        flat.append((progress,qual))
    if success<len(shots):
        a=[x for x,y in flat]
        return (-success,-sum(a)-.5*min(a),sum(y for x,y in flat),i)
    return (-success,0,sum(y for x,y in flat),i)
def keys(v):
    return (v[0],*v[1][-1][:2])
def varied(ranked,n,cap=3):
    out=[];count={}
    for r in ranked:
        k=keys(r[1])
        if count.get(k,0)<cap and r[1] not in out:out.append(r[1]);count[k]=count.get(k,0)+1
        if len(out)>=n:return out
    for r in ranked:
        if r[1] not in out:out.append(r[1])
        if len(out)>=n:break
    return out
def mutate(rng,v,mode=0):
    base,merges,dur,ph,edits=json.loads(pack(v))
    genes={(i,j):z for i,j,z in edits}
    count=6-len(merges)
    u=rng.random()
    if u<.21 and mode!=2:
        k=int(rng.integers(len(dur)-1))
        step=int(rng.choice([-1,1]))*int(rng.choice([1,1,1,2,3]))
        if min(dur[k][0]+step,dur[k+1][0]-step)>=1:
            dur[k][0]+=step;dur[k+1][0]-=step
    elif u<.25 and mode!=2:
        ph=(ph+int(rng.choice([-1,1])))%48
    elif u<.42 and mode==0:
        j=int(rng.integers(5));w=merges[-1][2]
        w[j]=int(np.clip(w[j]+rng.choice([-2,-1,1,2]),-2,10))
    n=int(rng.choice([1,1,2,3,4,7])) if u>=.42 or rng.random()<.4 else 0
    for _ in range(n):
        if genes and rng.random()<.23:k=list(genes)[int(rng.integers(len(genes)))]
        else:
            pose=int(rng.integers(count))
            if mode==0 and rng.random()<.45:pose=merges[-1][0]
            k=(pose,int(rng.integers(22)))
        size=int(rng.choice([1,2,3,5,8,12,18] if mode!=2 else [1,1,2,3,5,8]))
        value=genes.get(k,0)+size*int(rng.choice([-1,1]))
        if value and abs(value)<=50 and (k not in genes or rng.random()>.07):genes[k]=value
        else:genes.pop(k,None)
    return [base,merges,dur,ph,[[i,j,x] for (i,j),x in sorted(genes.items())]]
def evolve(pool,name,initial,seed,plan,size=144,begin=6,mode=0,nkeep=16):
    rng=np.random.default_rng(seed)
    a=training()
    parents=initial[:size]
    saved=[];start=time.monotonic()
    path=OUT/(name+'.jsonl')
    with path.with_suffix('.part').open('w') as f:
        for g,(h,n) in enumerate(plan):
            population=parents.copy()
            cache={pack(x) for x in population}
            while len(population)<size:
                p=parents[int(rng.integers(len(parents)))]
                x=mutate(rng,p,mode)
                tag=pack(x)
                if tag not in cache:
                    cache.add(tag);population.append(x)
            seeds=[a[(begin+g*2+i)%88] for i in range(n)]
            jobs=[(g*size+i,s,seeds,h) for i,s in enumerate(population)]
            rows=list(pool.map(run,jobs,chunksize=1))
            save(f,rows)
            ranked=sorted(rows,key=fitness)
            parents=varied(ranked,nkeep,3) if mode==0 and g<len(plan)*.55 else [v[1] for v in ranked[:nkeep]]
            if ranked[0][1] not in saved:saved.append(ranked[0][1])
            top=ranked[0]
            print(name,g,round(time.monotonic()-start),seeds,h,'full',sum(-fitness(r)[0]==n for r in rows),'best',top[0],keys(top[1]),[round(x,2) for x in fitness(top)[:3]],flush=True)
    path.with_suffix('.part').replace(path)
    best=parents.copy()
    for v in saved[::-1]:
        if v not in best:best.append(v)
    (OUT/(name+'.json')).write_text(json.dumps(dict(seed=seed,plan=plan,begin=begin,size=size,mode=mode,nkeep=nkeep,final=best),indent=2)+'\n')
    return best

def main(workers):
    data=sorted(read('five_merge'),key=fitness)
    parents=varied(data,56,6)
    with ProcessPoolExecutor(workers) as pool:
        evolve(pool,'five_evolve',parents,715042,[(4,2)]*5+[(6,2)]*5+[(9,2)]*4+[(14,2)]*5+[(22,2)]*5+[(32,2)]*4,size=176)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=20)
    main(ap.parse_args().workers)
