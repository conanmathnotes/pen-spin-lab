"""Finite lower bound: one frozen drop, six frozen target vectors, six
fixed duration slots. Enumerate EVERY assignment with replacement,
including the original. A failed 10 s bin is terminal for this criterion.
No angle fitting allowed in this particular test. Offsets are fixed too.
"""
import csv,time,json,argparse,itertools,hashlib
from copy import copy
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import numpy as np
from five_family import OUT,original,LABEL,sha
import sixscreen as sc
from phase48 import net
def check(job):
    seed,head=job
    p=original('E')
    m,start,fr,k,cut,pre=sc.prefix(seed)
    assert hashlib.sha256(pre.tobytes()).hexdigest()==json.loads((OUT/'refine_replay.json').read_text())['prefix_sha']
    # First three slots are the sixth pose's second half, first and second.
    prefix_ids=[head[2],head[0],head[1]]
    state=copy(start)
    a=np.empty((73,7));a[0]=state.qpos[22:]
    sc.advance(m,state,fr,np.repeat(p[prefix_ids],6,axis=0),a[1:])
    out=[]
    for tail in itertools.product(range(6),repeat=3):
        mapping=(*head[:2],*tail,head[2])
        loop=p[np.array(mapping)[LABEL]]
        d=copy(state)
        q=np.empty((2001,7));q[:73]=a
        outcome='pass';turns=0;least=1e6;stop=3600.
        for it in range(360):
            # Check the first 10 s in one-second chunks to stop at an early floor event.
            for lo,hi in ([(18,50)]+[(j,j+50) for j in range(50,500,50)] if it==0 else [(0,500)]):
                sc.advance(m,d,fr,loop[(it*500+np.arange(lo,hi))%48],q[lo*4+1:hi*4+1])
                if q[0:hi*4+1,2].min()<.116:
                    end,n,u=sc.metrics(q[:hi*4+1])
                    if end<len(u):
                        stop=it*10+end/200;turns+=n;outcome='floor'
                        break
            if outcome=='floor':break
            end,n,u=sc.metrics(q)
            assert end==2001
            turns+=n;least=min(least,abs(n))
            if abs(n)<1:
                outcome='slow';stop=(it+1)*10
                break
            q[0]=q[-1]
        out.append(dict(code=''.join(str(i+1) for i in mapping),n=len(set(mapping)),
                        stop=stop,reason=outcome,net=abs(turns),lowest='' if least==1e6 else least))
    return out
def main(workers):
    seed=845267
    info=json.loads((OUT/'refine_replay.json').read_text())
    assert info['seed']==seed and sha(original('E')[LABEL])==info['loop_sha']
    jobs=[(seed,head) for head in itertools.product(range(6),repeat=3)]
    t=time.monotonic()
    results=[]
    path=OUT/'fixed_six.csv'
    with ProcessPoolExecutor(workers) as pool,path.with_suffix('.part').open('w',newline='') as f:
        for task in as_completed([pool.submit(check,job) for job in jobs]):
            rows=task.result()
            if not results:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
            w.writerows(rows);f.flush();results.extend(rows)
            if len(results)%2160==0:print(len(results),round(time.monotonic()-t),Counter(r['reason'] for r in results),flush=True)
    assert len(results)==len(set(r['code'] for r in results))==6**6
    ref=next(r for r in results if r['code']=='123456')
    assert ref['reason']=='pass' and abs(ref['net']-info['post_turns'])<1e-7 and abs(ref['lowest']-info['min10'])<1e-7
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader()
        w.writerows(sorted(results,key=lambda r:r['code']))
    print('total',round(time.monotonic()-t),Counter((r['n'],r['reason']) for r in results),
          'min',min(r['n'] for r in results if r['reason']=='pass'),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=12)
    main(ap.parse_args().workers)
