"""A second look below five poses. Use net rotation, not just time to
the floor, to choose between failures. Cap the search at 20 s. For the
frozen tests stop after the first unsuccessful 10 s window or floor event.
"""
from five_family import *
from five_evolve import fitness,mutate,read
from fewer import reductions


def screen(pool):
    rng=np.random.default_rng(904169)
    a=training()
    old=sorted(read('four_polish_m'),key=fitness)
    parents=[r[1] for r in old]
    winners={}
    stream=OUT/'short_search.jsonl'
    with stream.with_suffix('.part').open('w') as f:
        for n,gens in [(4,24),(3,14),(2,9),(1,0)]:
            if n<4:
                cands=list(reductions([winners[str(n+1)]['spec']]))
                scores=list(pool.map(run,[(i,v,a[27:29],4) for i,v in enumerate(cands)],chunksize=4))
                save(f,scores)
                parents=[r[1] for r in sorted(scores,key=fitness)[:18]]
                print('targets',n,'merges',len(scores),'pass on either drop',
                      sum(any(t[0] for t in r[4]) for r in scores),flush=True)
            best=[]
            for g in range(gens):
                h=[5,8,12,16][min(g//6,3)] if n==4 else [4,6,8][min(g//5,2)]
                pop=parents[:]
                seen=set(map(pack,pop))
                while len(pop)<(112 if n==4 else 72):
                    v=mutate(rng,parents[int(rng.random()**1.3*len(parents))],1 if n==4 else 0)
                    tag=pack(v)
                    if tag not in seen:seen.add(tag);pop.append(v)
                scores=list(pool.map(run,[(10000+g*1000+i,v,a[32+2*g:34+2*g],h) for i,v in enumerate(pop)]))
                save(f,scores)
                parents=[r[1] for r in sorted(scores,key=fitness)[:12]]
                if parents[0] not in best:best.append(parents[0])
            final=parents+[v for v in best if v not in parents]
            scores=list(pool.map(run,[(90000+i,v,a[90:95],20)for i,v in enumerate(final)]))
            save(f,scores)
            r=min(scores,key=fitness)
            winners[str(n)]=dict(id=r[0],spec=r[1],loop_sha=sha(cycle(r[1])),targets=n)
            print('targets',n,'best',r[0],'turns',[s[2] for s in r[4]],flush=True)
    stream.with_suffix('.part').replace(stream)
    (OUT/'short_tables.json').write_text(json.dumps(winners,indent=2)+'\n')
    return winners


def test(job):
    seed,choices=job
    m,start,fr,k,cut,q=sc.prefix(seed)
    end,t,u=sc.metrics(q)
    ready=int(end==len(q) and min(abs(net(u[:1001])),abs(net(u[-1001:])))>=2)
    out=[]
    for n,c in choices.items():
        p=cycle(c['spec'])
        assert sha(p)==c['loop_sha'] and len(np.unique(p,axis=0))==int(n)
        rec=dict(seed=seed,targets=n,prefix=sha(q),cut_s=cut/50,ready=ready,stop_s='',net='',
                 passed_bins=0,reason='excluded')
        if ready:
            d=copy(start)
            path=np.empty((2001,7))
            path[0]=d.qpos[22:]
            total=0.
            for it in range(360):
                sc.advance(m,d,fr,p[(it*500+np.arange(500))%48],path[1:])
                end,z,_=sc.metrics(path)
                total+=z
                if end<len(path):
                    rec.update(stop_s=it*10+end/200,net=abs(total),reason='floor')
                    break
                if abs(z)<1:
                    rec.update(stop_s=(it+1)*10,net=abs(total),reason='slow')
                    break
                rec['passed_bins']+=1
                path[0]=path[-1]
            else:rec.update(stop_s=3600,net=abs(total),reason='pass')
        out.append(rec)
    sc.prefix.cache_clear()
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=7)
    args=ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        choices=screen(pool)
        with (OUT/'short_new.csv').open('w',newline='') as f:
            for i,rows in enumerate(pool.map(test,[(seed,choices) for seed in range(4215900,4215948)])):
                if not i:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
                w.writerows(rows)
    print('finished',flush=True)
