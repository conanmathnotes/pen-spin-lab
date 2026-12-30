"""Single-joint sensitivity scan. Starting from the frozen five_league,
perturb one of 5*22 joint targets in one direction at a time. Use one
common development drop throughout. Preserve failures and all candidates.
"""
from five_race import *

def grid(parent,delta):
    yield parent
    base,merges,widths,phase,edits=parent
    for i in range(len(unpack(parent)[0])):
        for j in range(22):
            for sign in [-1,1]:
                genes={(u,v):q for u,v,q in edits}
                genes[i,j]=genes.get((i,j),0)+delta*sign
                yield [base,merges,widths,phase,[[u,v,q] for (u,v),q in sorted(genes.items()) if q]]

def sweep(pool,src,name,drop,delta):
    parent=json.loads((OUT/(src+'_choice.json')).read_text())['spec']
    assert drop in training()
    pop=list(grid(parent,delta))
    assert len(set(sha(cycle(p)) for p in pop))==len(pop)
    jobs=[(i,v,[drop],3600) for i,v in enumerate(pop)]
    t=time.monotonic()
    rows=[]
    path=OUT/(name+'_h.jsonl')
    with path.with_suffix('.part').open('w') as f:
        for future in as_completed([pool.submit(run,j) for j in jobs]):
            r=future.result()
            save(f,[r]);rows.append(r)
            if len(rows)%10==0 or r[-1][0][0] or len(rows)==len(jobs):
                best=min(rows,key=rate)
                print(name,len(rows),round(time.monotonic()-t),sum(r[-1][0][0] for r in rows),
                      'best',best[0],best[-1][0][1],flush=True)
    rows.sort(key=lambda r:r[0])
    with path.open('w') as f:save(f,rows)
    save_choice(name,rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',default='five_league')
    ap.add_argument('--name',default='five_joints')
    ap.add_argument('--drop',type=int,default=845267)
    ap.add_argument('--delta',type=int,default=1)
    ap.add_argument('--workers',type=int,default=12)
    a=ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:sweep(pool,a.source,a.name,a.drop,a.delta)
