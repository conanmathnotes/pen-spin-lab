"""One full hour AFTER the common intervention (also measure 1h from release).

All 128 seeds of seven.csv. Drop and camera are identical in each pair.
The original 8-pose catch is unchanged until the first start of zero-based
pose 7 at/after 10 s. Both then run for another 3,600 s. No fitting to these
results. A floor hit by 60 s is terminal, so only those trials run for 60 s.
The other cases use the upstream evaluator for the complete duration.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
from hashlib import sha256
import argparse,csv,json,time
import numpy as np
import mujoco,paired
from phase48 import library,digest,net

ROOT=Path('unitree')
OUT=Path('results')
def sha(path):return sha256(path.read_bytes()).hexdigest()
def source():
    paired.verify(ROOT)
    with (OUT/'seven.csv').open() as f:
        ref={(int(r['seed']),8 if r['mode']=='normal' else 7):r for r in csv.DictReader(f)
             if r['mode'] in ('normal','replace7_late')}
    assert len(ref)==256
    return ref

def measure(job):
    seed,npose,ref=job
    ev=paired.evaluator(ROOT)
    m,d,fr=paired.scene(ROOT)
    play,loops,keys=library(ROOT)
    eye=ev.drop(m,d,seed)
    k=keys[digest(play(eye)[1])]
    assert k==int(ref['phase'])
    orig=loops[k]
    cut=500+(42-k-500)%48
    right=np.roll(orig,-cut,axis=0)
    assert np.array_equal(right[:6],loops[42][:6])
    if npose==7:
        right[:6]=orig[(cut-1)%48]
        assert abs(cut/50-float(ref['cut_s']))<1.e-10
    assert len(np.unique(right,axis=0))==npose
    left=orig[np.arange(cut)%48]
    if npose==8:assert np.array_equal(right,orig[(cut+np.arange(48))%48])
    ev.TICKS=3000 if ref['floor_s'] else 180000+cut
    take=ev.axis
    info={}
    def observe(q):
        u=take(q)
        if q.ndim!=2:return u
        path=q.base
        assert path.shape==(ev.TICKS*4+1,7)
        t=cut*4
        (g,)=np.flatnonzero(m.geom_bodyid==m.nbody-1)
        r,h=m.geom_size[g,:2]
        z=u[:,2]
        low=path[:,2]-r*np.sqrt(np.maximum(0,1-z*z))-h*abs(z)
        hits=np.flatnonzero(low<=0)
        end=int(hits[0]) if len(hits) else len(u)
        tick60=12000
        early=abs(net(u[:min(end,tick60+1)]))
        assert abs(early-float(ref['turns']))<1e-8,(seed,npose,early,ref['turns'])
        assert (str(end/200) if end<=tick60 else '')==ref['floor_s']
        assert (early>=10 and end>tick60)==bool(int(ref['passed']))
        score=abs(net(u[:min(end,720001)]))
        info.update(prefix_sha=sha256(path[:t+1].tobytes()).hexdigest(),
                    first60=early,floor_s=end/200 if len(hits) else '',
                    turns_at_3600=score,pass_at_3600=int(end>720000 and score>=10),
                    post_turns='',post_last10='',min10='',active_hour=0,
                    cycle_deg='',signed_last10_at_3600='',active_at_3600=0)
        if end>720000:
            info['signed_last10_at_3600']=net(u[718000:720001])
            info['active_at_3600']=int(abs(info['signed_last10_at_3600'])>=1 and score>=10)
        if not len(hits):
            w=u[t:]
            assert len(w)==720001
            info['post_turns']=abs(net(w))
            info['post_last10']=net(w[-2001:])
            info['min10']=min(abs(net(w[j:j+2001])) for j in range(0,720000,2000))
            info['active_hour']=int(info['min10']>=1.)
            a=np.unwrap(np.angle(w[:,0]+1j*w[:,1]))
            info['cycle_deg']=float(np.median(np.diff(a[::192]))*180/np.pi)
        return u
    ev.axis=observe
    def control(obs):
        assert np.array_equal(obs,eye)
        return left,right
    with patch.object(ev,'run_path',return_value={'play':control}):
        ok,turns=ev.evaluate(m,d,fr,ROOT/'365b.py',seed,None)
    assert info and not d.warning.number.any() and bool(ok)==(info['floor_s']=='' and turns>=10)
    return dict(seed=seed,poses=npose,phase=k,cut_s=cut/50,end_s=ev.TICKS/50,
                passed=int(ok),turns=float(turns),**info)

def run(workers,smoke):
    ref=source()
    # Use only baseline labels, never future results, for scheduling.
    seeds=list(range(1034200,1034328))
    if smoke:seeds=[seeds[0]]
    jobs=[(s,n,ref[s,n]) for s in seeds for n in (7,8)]
    start=time.monotonic()
    stem='hour78'
    path=OUT/(stem+'.csv')
    tmp=OUT/(stem+'.partial')
    out={}
    with ProcessPoolExecutor(workers) as pool, tmp.open('w',newline='') as f:
        for task in as_completed([pool.submit(measure,j) for j in jobs]):
            r=task.result()
            if not out:
                w=csv.DictWriter(f,fieldnames=list(r))
                w.writeheader()
            out[r['seed'],r['poses']]=r
            w.writerow(r)
            f.flush()
            if len(out)%16==0 or smoke:
                print(len(out),round(time.monotonic()-start),[(n,sum(v['active_hour'] for v in out.values() if v['poses']==n),
                     sum(v['poses']==n for v in out.values())) for n in (7,8)],flush=True)
    for s in seeds:assert out[s,7]['prefix_sha']==out[s,8]['prefix_sha']
    if smoke:return
    assert len(out)==256
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r))
        w.writeheader()
        w.writerows(out[key] for key in sorted(out))
    info=dict(data=sha(path),source=sha(OUT/'seven.csv'),script=sha(Path(__file__)),
        workers=workers,elapsed_s=time.monotonic()-start,numpy=np.__version__,mujoco=mujoco.__version__,
        prefix_pairs=128,checked_at_60=len(out))
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    run(a.workers,a.smoke)
