"""Change one visit to pose 4 of the same 1,2,3,4,5,4 cycle.
Control: the unchanged loop. For each visit substitute any other pose,
and change nothing else. The visit that crosses t=0 wraps around.
"""
import argparse,csv,json
from copy import copy
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sixscreen as sc
from five_family import sha,OUT,unpack
from phase48 import net


def job(row):
    seed=int(row['seed'])
    ref=json.loads((OUT/'five_race_choice.json').read_text())
    poses,ids=unpack(ref['spec'])
    assert sha(poses[ids])==ref['loop_sha']
    # In display order 1,2,3,4,5,4. The switch is 8 ticks into the last 4.
    shift=7
    x=np.roll(ids,-shift)
    assert x.tolist()==[0]*6+[1]*6+[2]*5+[3]*7+[4]*9+[3]*15
    m,start,fr,k,cut,q=sc.prefix(seed)
    assert sha(q)==row['prefix']
    out=[]
    for run,replacement in [(0,4)]+[(i,v) for i in [1,2] for v in [1,2,3,5]]:
        labels=x.copy()
        if run==1:labels[17:24]=replacement-1
        elif run==2:labels[33:48]=replacement-1
        seq=np.roll(labels,shift)
        assert len(set(seq))==5
        loop=poses[seq]
        d=copy(start)
        path=np.empty((12001,7))
        path[0]=d.qpos[22:]
        for j in range(6):
            sc.advance(m,d,fr,loop[(500*j+np.arange(500))%48],path[j*2000+1:(j+1)*2000+1])
            end,n,u=sc.metrics(path[:(j+1)*2000+1])
            if end<len(u):break
        bins=[abs(net(u[a:a+2001])) for a in range(0,end-2000,2000)]
        out.append(dict(seed=seed,prefix=sha(q),visit=run,replace=replacement,
                        segments=int(np.sum(seq!=np.roll(seq,1))),loop_sha=sha(loop),
                        floor_s=end/200 if end<len(u) else '',net=abs(n),
                        active10=int(bool(bins) and bins[0]>=1),
                        active60=int(len(bins)==6 and min(bins)>=1)))
    sc.prefix.cache_clear()
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=6)
    args=ap.parse_args()
    with (OUT/'five_race_new.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['ready']=='1']
    with ProcessPoolExecutor(args.workers) as pool,(OUT/'repeat_four.csv').open('w',newline='') as f:
        for i,group in enumerate(pool.map(job,rows)):
            if not i:w=csv.DictWriter(f,fieldnames=list(group[0]));w.writeheader()
            w.writerows(group)
    print(len(rows),'paired starts')
