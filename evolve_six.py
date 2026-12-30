"""Sparse mutations and selection. No holdout drops used for selection.
Per-generation samples are paired for all candidates, from A. Rank on
survival, then same-phase spread and upper quantiles of centre offset.
"""
import csv,json,argparse,time,hashlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from tune_six import OUT,cycle,run_one,batch

def mutate(rng,parent):
    genes={(i,j):z for i,j,z in parent}
    for _ in range(int(rng.choice([1,2,3,5,8]))):
        if genes and rng.random()<.35:
            key=list(genes)[int(rng.integers(len(genes)))]
        else:
            key=(int(rng.choice([4,5,3,2,1,0,4,5])),int(rng.integers(22)))
        v=genes.get(key,0)+int(rng.choice([-1,1]))*int(rng.choice([1,2,3,5,8,12,18]))
        if v and abs(v)<=30 and (key not in genes or rng.random()>.15):genes[key]=v
        else:genes.pop(key,None)
    return [[*k,v] for k,v in sorted(genes.items())]
def rating(rows,mode):
    x=sum(1-r['ok'] for r in rows)
    duration=sum(r['t'] for r in rows)
    mean=lambda a:sum(r[a] for r in rows)/len(rows)
    secondary=mean('xy_sd')+.5*mean('p95')+.2*mean('meanerr')
    if mode==1:secondary=1.4*mean('xy_sd')+.3*mean('p95')+.08*mean('maxerr')
    return x,-duration,secondary,rows[0]['id']

def evolve(pool,name='evo',seed=74825,rounds=12,size=112,h=32,mode=0):
    rng=np.random.default_rng(seed)
    with (OUT/'paired.csv').open() as f:
        seeds=sorted(int(r['seed']) for r in csv.DictReader(f) if r['mode']=='baseline' and int(r['passed']))
    parents=[[],[[2,14,-5]],[[3,16,-5]],[[5,13,12]],[[0,14,-5]],[[5,13,5]],[[2,4,5]]]
    if mode==1:parents=json.loads((OUT/'evo.json').read_text())['parents'][:8]
    elite=[]
    start=time.monotonic()
    path=OUT/(name+'.csv')
    offset=64 if not mode else 0
    with path.with_suffix('.partial').open('w',newline='') as f:
        for g in range(rounds):
            candidates=parents.copy()
            while len(candidates)<size:
                parent=parents[int(rng.integers(len(parents)))]
                child=mutate(rng,parent)
                if child not in candidates:candidates.append(child)
            shots=seeds[offset+2*g:offset+2*g+2]
            assert len(shots)==2
            tasks=[(g*size+i,spec,s,h) for i,spec in enumerate(candidates) for s in shots]
            rows=list(pool.map(run_one,tasks))
            if not g:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
            w.writerows(rows);f.flush()
            order=sorted(range(size),key=lambda i:rating(rows[2*i:2*i+2],mode))
            parents=[candidates[i] for i in order[:12]]
            for i in order[:2]:
                if candidates[i] not in elite:elite.append(candidates[i])
            k=order[0]
            print(name,g,round(time.monotonic()-start),rating(rows[k*2:k*2+2],mode),parents[0],flush=True)
    path.with_suffix('.partial').replace(path)
    finalists=parents.copy()
    for item in elite[::-1]:
        if item not in finalists:finalists.append(item)
    v=seeds[90:94] if not mode else seeds[30:34]
    a=batch(pool,name+'150',list(enumerate(finalists[:28])),v,150)
    jobs=a[:8]
    b=batch(pool,name+'h',jobs,seeds[94:98] if not mode else seeds[34:38],3600)
    choice=b[0]
    result=dict(seed=seed,rounds=rounds,size=size,h=h,mode=mode,parents=parents,ordered=b,chosen=choice,
                loop_sha=hashlib.sha256(cycle(choice[1]).tobytes()).hexdigest())
    (OUT/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print('chosen',choice,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=20)
    p.add_argument('--second',action='store_true')
    a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        if a.second:evolve(pool,'refine',82035,rounds=13,h=45,mode=1)
        else:evolve(pool)
