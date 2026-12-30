"""Reduced-table adapter, full-hour check, and frozen-table validation.
The original observation is used once. No knowledge of the trial seed is
provided to play(). All scoring, including admission, is offline.
"""
from pathlib import Path
from functools import lru_cache
import os,json,csv,hashlib,argparse,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import sys
# The upstream command launches unitree/eval.py, which adds unitree/
# instead of this controller's sibling modules to the module search path.
HERE=str(Path(__file__).resolve().parent)
if HERE not in sys.path:sys.path.insert(0,HERE)
import sixscreen as sc
from five_family import cycle,unpack,sha,measure,OUT
from phase48 import net,digest
import paired

def prepare():
    # Only the small parameter files are needed for playback from a release.
    import five_family
    if Path('evidence/refine.json').is_file():five_family.OUT=Path('evidence')
@lru_cache(None)
def table(name):
    prepare()
    path=OUT/(name+'_choice.json')
    if not path.is_file():path=Path('evidence')/path.name
    info=json.loads(path.read_text())
    p,idx=unpack(info['spec'])
    loop=p[idx]
    assert sha(loop)==info['loop_sha'] and len(np.unique(loop,axis=0))==info['targets']
    return loop
def play(eye):
    name=os.environ.get('EP07_TABLE','five_polish')
    loop=table(name)
    base,loops,keys,_,ev=sc.assets()
    _,schedule=base(eye)
    k=keys[digest(schedule)]
    cut=500+(42-k-500)%48
    return loops[k][np.arange(cut)%48].tolist(),loop.tolist()

def trial(job):
    name,seed=job
    p=table(name)
    m,d,fr,k,cut,q=sc.prefix(seed)
    end,t,u=sc.metrics(q)
    f,l=abs(net(u[:1001])),abs(net(u[-1001:]))
    ready=int(end==len(q) and f>=2 and l>=2)
    r=dict(seed=seed,phase=k,cut_s=cut/50,prefix=sha(q),ready=ready,initial=f,last=l,
           pre_floor=end/200 if end<len(q) else '',floor_s='',time_s='',net='',min10='',active=0)
    if ready:
        ok,t,n,last,low,sd,upper,hit=measure(p,seed,3600,True)
        r.update(floor_s=t if hit else '',time_s=t,net=n,min10=low,active=ok)
    sc.prefix.cache_clear()
    return r
def confirm(name,workers,group):
    if group=='new':seeds=range(4215900,4215948)
    elif group=='reserve':seeds=range(6728000,6728512)
    elif group=='extra':seeds=range(7902100,7902260)
    elif group=='matched':
        with (OUT/'slot_long.csv').open() as f:
            expected={int(r['seed']):r['prefix_sha'] for r in csv.DictReader(f) if r['mask']=='31'}
        seeds=sorted(expected)
    else:raise ValueError(group)
    path=OUT/(name+'_'+group+'.csv')
    rows=[]
    t=time.monotonic()
    with ProcessPoolExecutor(workers) as pool,path.with_suffix('.part').open('w',newline='') as f:
        for future in as_completed([pool.submit(trial,(name,s)) for s in seeds]):
            r=future.result()
            if not rows:
                w=csv.DictWriter(f,fieldnames=list(r));w.writeheader()
            if group=='matched':assert r['prefix']==expected[r['seed']] and r['ready']
            w.writerow(r);f.flush()
            rows.append(r)
            if len(rows)%8==0 or r['active']:print(name,group,len(rows),sum(t['active'] for t in rows),round(time.monotonic()-t),flush=True)
    rows.sort(key=lambda r:r['seed'])
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(name,group,len(rows),'ready',sum(r['ready'] for r in rows),'active',sum(r['active'] for r in rows),
          'longest',max((r['time_s'],r['seed']) for r in rows if r['ready']),flush=True)

def full(name,seed,store=False,extra=False):
    os.environ['EP07_TABLE']=name
    m,d,fr=paired.scene(sc.ROOT)
    m.dof_frictionloss[:22]=fr[0]
    ev=paired.evaluator(sc.ROOT)
    intro,p=play(ev.drop(m,d,seed))
    cut=len(intro)
    assert 500<=cut<548
    ev.TICKS=cut+180000
    axis=ev.axis
    data={}
    def observer(q):
        if q.ndim==2:data['traj']=q.base
        return axis(q)
    ev.axis=observer
    passed,turns=ev.evaluate(m,d,fr,Path(__file__),seed,None)
    assert 'traj' in data and not d.warning.number.any()
    q=data['traj']
    end,_,u=sc.metrics(q)
    f=4*cut
    assert len(u)==f+720001
    a=u[:f+1]
    ready=bool(end>f and min(abs(net(a[:1001])),abs(net(a[-1001:])))>=2)
    v=u[f:end]
    windows=[net(v[j:j+2001]) for j in range(0,len(v)-2000,2000)]
    result=dict(name=name,seed=seed,cut=cut/50,ready=ready,distinct=int(len(np.unique(p,axis=0))),
        loop_sha=sha(np.array(p)),trajectory_sha=sha(q),prefix=sha(q[:f+1]),upstream=bool(passed),
        post_turns=abs(net(v)),official_turns=float(turns),floor_after=(end-f)/200 if end<len(q) else None,
        active=bool(ready and passed and len(windows)==360 and min(map(abs,windows))>=1),
        min10=min(map(abs,windows),default=0),bins=windows)
    print({k:v for k,v in result.items() if k!='bins'},flush=True)
    if store:(OUT/(name+('_extra' if extra else '')+'_proof.json')).write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--seed',type=int)
    ap.add_argument('--workers',type=int,default=12)
    ap.add_argument('--confirm',choices=['new','matched','reserve','extra'])
    ap.add_argument('--store',action='store_true')
    ap.add_argument('--extra',action='store_true',help='Use a separate proof filename for the extra cohort')
    a=ap.parse_args()
    if a.confirm:confirm(a.name,a.workers,a.confirm)
    else:
        result=full(a.name,a.seed,a.store,a.extra)
        if not result['active']:raise SystemExit(1)
