"""Continuous-run validation of the primary six-target method.
Starts at release for every seed. Preserve all failures and stop after a
detected floor hit. For survivors, run 3600 seconds from the switch.
The spatial history up to the intervention is checked against both other
methods offline. Check scores and first hits against a 60 s upstream run.
"""
from pathlib import Path
import hashlib,time,json,csv,argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import sixscreen as sc
from sixvalidate import build,PRIMARY,COHORT,OUT
from phase48 import net

def measure(task):
    seed,ref=task
    m,d,fr,k,cut,pre=sc.prefix(seed)
    p,boundary=build(k,PRIMARY)
    assert boundary==cut and abs(float(ref['cut_s'])-cut/50)<1e-10
    z0=cut*4
    path=np.empty((z0+720001,7))
    path[:z0+1]=pre
    end=z0
    # The last two intervals straddle the release-based 3600s mark.
    # Checking the floor in ten second blocks saves time on late failures.
    # The final scoring pass uses the very first 5 ms hit in each history.
    for j in range(360):
        cmd=p[(j*500+np.arange(500))%48]
        block=path[end+1:end+2001]
        sc.advance(m,d,fr,cmd,block)
        end+=2000
        if j==0:
            if sc.metrics(path[:end+1])[0]<=end:break
        elif np.min(block[:,2])<.116 and sc.metrics(block)[0]<len(block):break
    end_index,turns,u=sc.metrics(path[:end+1])
    floor=end_index<=end
    if not floor:assert end==z0+720000
    assert (str(end_index/200) if end_index<=12000 and floor else '')==ref['floor_s']
    initial=abs(net(u[:min(12001,end_index)]))
    assert abs(initial-float(ref['turns']))<1e-8,(seed,initial,ref['turns'])
    score=abs(net(u[:min(end_index,720001)]))
    info=dict(seed=seed,poses=6,phase=k,cut_s=cut/50,end_s=end/200,
              passed=int(not floor and abs(turns)>=10),turns=abs(turns),
              prefix_sha=hashlib.sha256(pre.tobytes()).hexdigest(),first60=initial,
              floor_s=end_index/200 if floor else '',turns_at_3600=score,
              pass_at_3600=int(end_index>720000 and score>=10),
              post_turns='',post_last10='',min10='',active_hour=0,cycle_deg='',
              signed_last10_at_3600='',active_at_3600=0)
    if end_index>720000:
        v=net(u[718000:720001])
        info.update(signed_last10_at_3600=v,active_at_3600=int(abs(v)>=1 and score>=10))
    if not floor:
        w=u[z0:]
        least=min(abs(net(w[j:j+2001])) for j in range(0,720000,2000))
        az=np.unwrap(np.angle(w[:,0]+1j*w[:,1]))
        info.update(post_turns=abs(net(w)),post_last10=net(w[-2001:]),min10=least,
                    active_hour=int(least>=1.),cycle_deg=float(np.median(np.diff(az[::192]))*180/np.pi))
    sc.prefix.cache_clear()
    return info

def run(workers):
    with (OUT/'sixvalidate.csv').open() as f:
        base={int(r['seed']):r for r in csv.DictReader(f) if r['mode']=='primary'}
    assert sorted(base)==list(COHORT)
    path=OUT/'sixhour.csv'
    start=time.monotonic()
    rows={}
    with ProcessPoolExecutor(workers) as pool,path.with_suffix('.partial').open('w',newline='') as f:
        for t in as_completed([pool.submit(measure, (s,base[s])) for s in COHORT]):
            r=t.result()
            if not rows:
                w=csv.DictWriter(f,fieldnames=list(r))
                w.writeheader()
            rows[r['seed']]=r
            w.writerow(r)
            f.flush()
            if len(rows)%16==0:print('six',len(rows),round(time.monotonic()-start),sum(x['active_hour'] for x in rows.values()),flush=True)
    assert len(rows)==128
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r))
        w.writeheader()
        w.writerows(rows[s] for s in COHORT)
    info=dict(data=hashlib.sha256(path.read_bytes()).hexdigest(),workers=workers,
              primary=PRIMARY,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              elapsed_s=time.monotonic()-start,checked_at_60=len(rows))
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    run(a.workers)
