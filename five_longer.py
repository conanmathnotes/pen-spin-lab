"""Select for longer runs with a two-round survival gate on training drops.
An early failure omits the second round (not a held-out success estimate).
All rows, rejected candidates included, go to JSONL files.
"""
from five_polish import *
from five_family import rate
from five_evolve import read
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
def spread(row):
    parts=row[-1]
    successes=sum(p[0] for p in parts)
    # The first, shorter qualifying trial is separate from the longer test.
    last=parts[-1]
    d=sum(z[5]+.38*z[6] for z in parts)
    return (-successes,0 if successes==len(parts) else -sum(p[1] for p in parts),d,row[0])
def split_job(pool,items,seeds,h):
    jobs=[(i,v,[s],h) for i,v in items for s in seeds]
    parts=list(pool.map(run,jobs))
    return [[i,v,seeds,h,[part[4][0] for part in parts[m*len(seeds):(m+1)*len(seeds)]]] for m,(i,v) in enumerate(items)]

def staged(pool,name,vs,first,second,count=9,n=5,off=96):
    train=training()
    ranked=[]
    for tag,h,limit,delta in [('s',first,min(len(vs),20),0),('m',second,count,4),('h',3600,n,8)]:
        ids=list(enumerate(vs[:limit])) if not ranked else [(r[0],r[1]) for r in ranked[:limit]]
        rows=split_job(pool,ids,train[off+delta:off+delta+4],h)
        with (OUT/(name+'_'+tag+'.jsonl')).open('w') as f:save(f,rows)
        ranked=sorted(rows,key=rate)
        print(name,tag,'wins',[sum(t[0] for t in r[-1]) for r in ranked],
              'max',max(t[1] for r in ranked for t in r[-1]),'top',ranked[0][0],flush=True)
    r=ranked[0]
    record=dict(ordered=[x[0] for x in ranked],winner=r[0],spec=r[1],loop_sha=sha(cycle(r[1])),
                targets=len(unpack(r[1])[0]),success=[s for s,v in zip(r[2],r[-1]) if v[0]])
    (OUT/(name+'_choice.json')).write_text(json.dumps(record,indent=2)+'\n')

def league(pool,stem,parents,rand,plan,off):
    train=training()
    rng=np.random.default_rng(rand)
    high=[]
    t=time.monotonic()
    with (OUT/(stem+'.part')).open('w') as f:
        for g,(size,short_h,long_h) in enumerate(plan):
            seeds=[train[(off+g*2+i)%85] for i in range(2)]
            pop=parents.copy()
            seen=set(pack(x) for x in pop)
            while len(pop)<size:
                father=parents[int(rng.random()**1.35*len(parents))]
                child=varied_child(rng,father,1)
                z=pack(child)
                if z not in seen:
                    seen.add(z);pop.append(child)
            rows=list(pool.map(short,[(i+g*1000,v,[seeds[0]],short_h) for i,v in enumerate(pop)]))
            save(f,rows)
            eligible=sorted(rows,key=spread)[:max(12,size//3)]
            trials=list(pool.map(short,[(r[0],r[1],[seeds[1]],long_h) for r in eligible]))
            save(f,trials)
            duo=[[r[0],r[1],seeds,long_h,r[4]+later[4]] for r,later in zip(eligible,trials)]
            finalists=sorted(duo,key=spread)
            parents=[r[1] for r in finalists[:8]]
            if parents[0] not in high:high.append(parents[0])
            print(stem,g,round(time.monotonic()-t),[sum(r[-1][0][0] for r in group) for group in (rows,trials)],
                  finalists[0][0],round(-spread(finalists[0])[1],2),round(spread(finalists[0])[2],3),flush=True)
    (OUT/(stem+'.part')).replace(OUT/(stem+'.jsonl'))
    for r in reversed(high):
        if r not in parents:parents.append(r)
    (OUT/(stem+'.json')).write_text(json.dumps(dict(seed=rand,plan=plan,off=off,final=parents),indent=2)+'\n')
    return parents

def main(pool,source,name):
    start=sorted(read(source+'_m'),key=rate)
    parent=[r[1] for r in start]
    plan=[(86,24,55)]*6+[(70,32,96)]*6+[(64,48,140)]*4
    a=league(pool,name,parent,262815,plan,41)
    staged(pool,name,a,95,360)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('source')
    ap.add_argument('output')
    ap.add_argument('--workers',type=int,default=18)
    a=ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:main(pool,a.source,a.output)
