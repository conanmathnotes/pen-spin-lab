"""EP07: isolate sustaining motion from catching, then extend the clock.
Before running: first 32 successful baseline seeds, ascending. Alter commands only
at a complete pose boundary at or after 10 s. Main maintenance readout: no floor
contact and >=1 absolute net effective turn in the LAST 10 s. Also record the
original pass flag to catch a possible early-score artifact. Long run: first 16
of these seeds for 10 min each, first of the 16 for 1 h, no resetting. Measure
every 10 s, count signed azimuth windings and compare axes one cycle apart.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from unittest.mock import patch
import csv
import json
import time
import numpy as np
import mujoco
import paired
from phase48 import library,digest,net

MODES=['normal','hold','reverse','permuted','ms80','ms100','ms140','ms160',
       'index','middle','ring','little','thumb']
FINGERS=MODES[8:]

def plan(m,original,phase,mode):
    # Preserve all earlier ticks, then restart at the next complete pose.
    cut=500+(-(phase+500))%6
    p=original[(cut+np.arange(8)*6)%48]
    assert np.array_equal(p[0],original[cut%48])
    old=original[(cut-1)%48]
    if mode=='hold':
        return original[np.arange(cut)%48],old[None,:],cut
    if mode=='reverse':
        p=p[[0,7,6,5,4,3,2,1]]
    if mode=='permuted':
        p=p[[0,2,5,3,7,1,4,6]]
    if mode in FINGERS:
        which=[i for i in range(22) if f'right_{mode}_' in m.joint(i).name]
        assert len(which) in (4,5)
        p[:,which]=old[which]
    width=int(mode[2:])//20 if mode.startswith('ms') else 6
    cycle=np.repeat(p,width,axis=0)
    if mode=='normal':
        assert np.array_equal(cycle,original[(cut+np.arange(48))%48])
    return original[np.arange(cut)%48],cycle,cut

def worker(task):
    src,seed,mode,seconds=task
    ev=paired.evaluator(src)
    m,d,fr=paired.scene(src)
    eye=ev.drop(m,d,seed)
    play,loops,keys=library(src)
    _,orig=play(eye)
    k=keys[digest(orig)]
    left,right,cut=plan(m,loops[k],k,mode)
    ev.TICKS=int(seconds*50)
    origaxis=ev.axis
    metrics={}
    def observe(quat):
        a=origaxis(quat)
        if a.ndim!=2:return a
        q=quat.base
        assert q.shape==(seconds*200+1,7)
        (pen,)=np.flatnonzero(m.geom_bodyid==m.nbody-1)
        r,h=m.geom_size[pen,:2]
        low=q[:,2]-np.abs(a[:,2])*h-r*np.sqrt(np.maximum(0.,1.-a[:,2]**2))
        hits=np.flatnonzero(low<=0)
        end=int(hits[0]) if len(hits) else len(q)
        metrics['floor_s']=end/200 if len(hits) else ''
        metrics['turns_at_60']=abs(net(a[:min(12001,end)]))
        metrics['last10']=net(a[-2001:]) if not len(hits) else ''
        metrics['maintained']=int(not len(hits) and abs(metrics['last10'])>=1.)
        metrics['min_10s_after_10']=metrics['signed_azimuth']=metrics['min_xy']=''
        for col in ['half_turn_dot','two_cycle_dot','phase_error_deg','cycles','median_cycle_deg']:
            metrics[col]=''
        if not len(hits):
            window=[abs(net(a[j:j+2001])) for j in range(2000,len(a)-1,2000)]
            metrics['min_10s_after_10']=min(window)
            begin=4000
            v=a[begin:,0]+1j*a[begin:,1]
            metrics['min_xy']=np.min(abs(v))
            az=np.unwrap(np.angle(v))
            metrics['signed_azimuth']=(az[-1]-az[0])/(2*np.pi)
            # Compare equal phases of the actual command, from t=20 s on.
            dur=len(right)*4
            if mode!='hold':
                dots=lambda stride: float(np.mean(np.sum(a[begin:-stride]*a[begin+stride:],axis=1)))
                metrics['half_turn_dot']=dots(dur)
                metrics['two_cycle_dot']=dots(2*dur)
                da=np.diff(az[::dur])*180/np.pi
                metrics['cycles']=len(da)
                metrics['phase_error_deg']=float(np.mean(abs(abs(da)-180)))
                metrics['median_cycle_deg']=np.median(da)
        return a
    ev.axis=observe
    def select(obs):
        assert np.array_equal(obs,eye)
        return left,right
    with patch.object(ev,'run_path',return_value={'play':select}):
        ok,turns=ev.evaluate(m,d,fr,src/'365b.py',seed,None)
    if d.warning.number.any() or not metrics:
        raise RuntimeError((seed,mode,seconds,"solver warning or no trace"))
    return dict(seed=seed,phase=k,mode=mode,seconds=seconds,cut_s=cut/50 if mode!='normal' else '',
                passed=int(ok),turns=float(turns),**metrics)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--upstream',type=Path,default=Path('unitree'))
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--batch',choices=['timing','long'],required=True)
    a=p.parse_args()
    paired.verify(a.upstream)
    with (a.out/'paired.csv').open() as f:
        ref={int(r['seed']):float(r['turns']) for r in csv.DictReader(f)
             if r['mode']=='baseline' and r['passed']=='1'}
    seeds=sorted(ref)[:32]
    assert len(seeds)==32 and seeds[0]==845230
    jobs=[(a.upstream,s,mode,60) for s in seeds for mode in MODES] if a.batch=='timing' else [
        (a.upstream,seeds[0],'normal',3600)]+[(a.upstream,s,'normal',600) for s in seeds[:16]]
    rows=[]
    path=a.out/(a.batch+'.csv')
    started=time.monotonic()
    with ProcessPoolExecutor(a.workers) as pool, path.with_suffix('.partial').open('w',newline='') as f:
        for row in pool.map(worker,jobs):
            if row['mode']=='normal':
                assert abs(row['turns_at_60']-ref[row['seed']])<1e-8, row
            if not rows:
                w=csv.DictWriter(f,fieldnames=list(row))
                w.writeheader()
            rows.append(row)
            w.writerow(row)
            f.flush()
            if len(rows)%104==0:print(len(rows),time.monotonic()-started,flush=True)
    path.with_suffix('.partial').replace(path)
    info=dict(workers=a.workers,seconds=time.monotonic()-started,
              data=sha256(path.read_bytes()).hexdigest(),script=sha256(Path(__file__).read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    for key in dict.fromkeys((r['mode'],r['seconds']) for r in rows):
        vs=[r for r in rows if (r['mode'],r['seconds'])==key]
        print(key,len(vs),sum(r['passed'] for r in vs),sum(r['maintained'] for r in vs))
    print(info)
if __name__=='__main__':
    main()
