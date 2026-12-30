"""Test many small changes for a full hour on TRAINING drops.
Do not discard unusual long trajectories. All failures count. The longest
trial is the discovery example, not an estimate of future success.
"""
from five_longer import *
from concurrent.futures import as_completed
from five_family import sha,original
def pool_of(stems):
    Vs=[]
    for name in stems:
        rows=sorted(read(name+'_m'),key=rate)
        for r in rows[:4]:
            if r[1] not in Vs:Vs.append(r[1])
    return Vs
def samples(stems,n,seed,level=1):
    rng=np.random.default_rng(seed)
    seen=set()
    choices=pool_of(stems)
    def edit(v):
        x=json.loads(pack(v))
        u=rng.random()
        if u<.19:
            p,labels=unpack(x)
            offset=int(rng.integers(48));dur=int(rng.choice([1,1,2,2,3]))
            ix=(offset+np.arange(dur))%48
            labels[ix]=rng.integers(len(p))
            if len(set(labels))!=len(p):return v
            x[2]=compact(labels);x[3]=0
        elif u<.37:
            k=int(rng.integers(len(x[2])-1))
            step=int(rng.choice([-2,-1,1,2]))
            if min(x[2][k][0]+step,x[2][k+1][0]-step)<1:return v
            x[2][k][0]+=step;x[2][k+1][0]-=step
        else:
            x=varied_child(rng,x,1 if rng.random()<.7 else 0)
        return x
    runs=[]
    for j in range(0,n):
        while True:
            if j<len(choices):x=choices[j]
            else:
                v=choices[int(rng.integers(len(choices)))]
                x=edit(v)
                if level>1 and rng.random()<.33:x=edit(x)
            tag=sha(cycle(x))
            if tag not in seen:
                seen.add(tag);runs.append(x);break
            if j<len(choices):raise ValueError('Duplicate parents')
    return runs
def save_choice(name,rows):
    r=min(rows,key=rate)
    result=dict(ordered=[x[0] for x in sorted(rows,key=rate)],winner=r[0],spec=r[1],
                loop_sha=sha(cycle(r[1])),targets=len(unpack(r[1])[0]),success=[s for s,v in zip(r[2],r[-1]) if v[0]])
    (OUT/(name+'_choice.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(name,'chosen',r[0],result['success'],flush=True)

def search(pool,stems,n,seed,output,level):
    args=samples(stems,n,seed,level)
    seeds=training()[74:82]
    jobs=[(i,v,[seeds[i%len(seeds)]],3600) for i,v in enumerate(args)]
    t=time.monotonic()
    rows=[]
    path=OUT/(output+'_h.jsonl')
    with path.with_suffix('.part').open('w') as f:
        for future in as_completed([pool.submit(run,j) for j in jobs]):
            r=future.result()
            save(f,[r]);rows.append(r)
            if len(rows)%25==0 or r[-1][0][0] or len(rows)==len(jobs):
                best=min(rows,key=rate)
                print(output,len(rows),round(time.monotonic()-t),sum(r[-1][0][0] for r in rows),
                      'best',best[0],best[-1][0][1],flush=True)
    rows.sort(key=lambda r:r[0])
    with path.open('w') as f:save(f,rows)
    save_choice(output,rows)
    top=sorted(rows,key=rate)[:12]
    more=split_job(pool,[(r[0],r[1]) for r in top],training()[82:85],420)
    with (OUT/(output+'_m.jsonl')).open('w') as f:save(f,more)
    print('check',[(r[0],sum(z[0] for z in r[-1])) for r in sorted(more,key=rate)],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='five_race')
    p.add_argument('--stems',nargs='+',default=['five_blocks','five_polish','five_league'])
    p.add_argument('--workers',type=int,default=14)
    p.add_argument('--n',type=int,default=480)
    p.add_argument('--seed',type=int,default=614115)
    p.add_argument('--level',type=int,default=1)
    a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:search(pool,a.stems,a.n,a.seed,a.name,a.level)
