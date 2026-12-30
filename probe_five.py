"""Two follow-ups: swap the two five-pose tables on their successful drops,
then nudge the original 8-pose controller when it starts pose 3. No changes
to the remaining commands. All velocity changes are in the world +X direction.
"""
from copy import copy
import numpy as np
import csv, argparse
from concurrent.futures import ProcessPoolExecutor
from five_family import OUT,sha,training
from phase48 import net
from reduced_player import table,trial
import sixscreen as sc


def probe(seed):
    m,state,fr,k,cut,pre=sc.prefix(seed)
    play,loops,keys,params,ev=sc.assets()
    loop=loops[k]
    # Roll forward from the start of 8 to the next start of 3.
    i=cut+18
    assert (i+k)%48==12 and np.array_equal(loop[i%48],params[2])
    assert np.array_equal(loop[(i+6)%48],params[3])
    pos=np.empty((12001,7))
    pos[:cut*4+1]=pre
    start=copy(state)
    sc.advance(m,start,fr,loop[np.arange(cut,i)%48],pos[4*cut+1:i*4+1])
    assert abs(start.time-i/50)<1e-7
    prefix=sha(pos[:4*i+1])
    records=[]
    for dv in (0.,.1,.5):
        d=copy(start)
        d.qvel[22]+=dv
        sc.advance(m,d,fr,loop[np.arange(i,3000)%48],pos[4*i+1:])
        end,n,u=sc.metrics(pos)
        hit=end<len(pos)
        records.append(dict(seed=seed,phase=k,at_s=i/50,prefix=prefix,dv=dv,
                            floor_s=end/200 if hit else '',turns=abs(n),
                            next_pose_clear=int(end>4*(i+6)),
                            last10=abs(net(u[-2001:])) if not hit else '',
                            pass60=int(not hit and abs(n)>=10)))
    sc.prefix.cache_clear()
    return records


def save_rows(name,items):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=12)
    args=ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        a,b=map(table,['five_race','five_race2'])
        diff=np.argwhere(a!=b)
        assert diff.tolist()==[[i,7] for i in range(7,13)] and np.allclose(b[7:13,7]-a[7:13,7],.02)
        tasks=[(name,s) for s in [6728293,7902179] for name in ['five_race','five_race2']]
        jobs=[pool.submit(trial,t) for t in tasks]
        records=[r for group in pool.map(probe,training()) for r in group]
        with (OUT/'paired.csv').open() as f:
            ref={int(r['seed']):float(r['turns']) for r in csv.DictReader(f) if r['mode']=='baseline'}
        assert all(abs(r['turns']-ref[r['seed']])<1e-7 and r['pass60'] for r in records if not r['dv'])
        save_rows('pose3_push',records)
        for dv in [0.,.1,.5]:
            rows=[r for r in records if r['dv']==dv]
            print('push',dv,len(rows),sum(r['next_pose_clear'] for r in rows),
                  sum(r['pass60'] for r in rows),flush=True)
        pairs=[]
        for (name,s),future in zip(tasks,jobs):
            r=future.result()
            print(name,s,r['time_s'],r['net'],r['active'],flush=True)
            pairs.append(dict(arm=name,**r))
        save_rows('cross_five',pairs)
