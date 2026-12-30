"""Apply a pre-intervention definition of 'already spinning' to all C drops.
Separate from the unconditional 128 and previously used one-minute sample.
Never select on the new controller's survival or post-switch speed.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib,csv
from sixvalidate import COHORT,OUT
from sixscreen import prefix,metrics
from phase48 import net

def score(seed):
    m,d,fr,k,cut,pre=prefix(seed)
    end,turns,u=metrics(pre)
    start=abs(net(u[:1001]))
    last=abs(net(u[-1001:]))
    floor=end<len(pre)
    out=dict(seed=seed,phase=k,cut_s=cut/50,
        prefix_sha=hashlib.sha256(pre.tobytes()).hexdigest(),
        before_floor_s=end/200 if floor else '',
        first5=start if not floor else '',last5=last if not floor else '',
        ready=int(not floor and start>=2 and last>=2))
    prefix.cache_clear()
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(score,COHORT))
    with (OUT/'catch_check.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('ready',sum(r['ready'] for r in rows),'no floor',sum(r['before_floor_s']=='' for r in rows))
    print('no floor but not ready',[(r['seed'],r['first5'],r['last5']) for r in rows if not r['ready'] and r['before_floor_s']==''])
