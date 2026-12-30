"""EP07. Each row of the map replays one identical drop at all 48 offsets.

Predictions fixed before the run: matched offsets should beat uniform starts,
success bands should move with the measured axis, and some missed drops should
be recoverable by timing alone. Preserve all failures. No early termination on
floor contact. Negative results count. No upstream policy data embedded here.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import csv
import json
from pathlib import Path
from runpy import run_path
from time import monotonic
from unittest.mock import patch
import mujoco
import numpy as np
import paired

def digest(a):
    return sha256(np.asarray(a,dtype="<f8").tobytes()).hexdigest()

def library(root):
    play=run_path(str(root/"365b.py"))["play"]
    # A synthetic reading for which the pinned policy starts at tick 18.
    intro,seq=play([0.,0.,0.,1.,0.,0.])
    assert not intro and np.shape(seq)==(48,22)
    ref=np.roll(np.array(seq),18,axis=0)
    assert np.array_equal(ref, np.repeat(ref[::6],6,axis=0))
    loops=[np.roll(ref,-k,axis=0) for k in range(48)]
    keys={digest(a):i for i,a in enumerate(loops)}
    assert len(keys)==48
    return play,loops,keys

def fixed_drop(m,d,index):
    # A level cylinder at a fixed world position. Only yaw varies. No camera noise.
    mujoco.mj_resetData(m,d)
    d.qpos[:22]=0.
    d.qpos[22:25]=(-.100,0.,.50)
    a=np.pi*index/48
    d.qpos[25:]=np.cos(a),0.,0.,np.sin(a)
    mujoco.mj_forward(m,d)
    palm=d.xmat[1].reshape(3,3)
    xyz=(d.qpos[22:25]-d.xpos[1])@palm
    axis=np.array([np.cos(2*a),np.sin(2*a),0])@palm
    return [*(.25*np.tanh(4*xyz)),*axis]

def net(a):
    z=a[:,0]+1j*a[:,1]
    return float(np.imag(np.vdot(z[:-1],z[1:]))/(2*np.pi))

def worker(job):
    root,mode,seed,lo,hi=job
    ev=paired.evaluator(root)
    play,loops,keys=library(root)
    m,d,fr=paired.scene(root)
    if mode=="yaw":
        ev.drop=fixed_drop
    m.dof_frictionloss[:22]=fr[0]
    eye=ev.drop(m,d,seed)
    a,selected=play(eye)
    chosen=keys[digest(selected)]
    assert not a and np.array_equal(selected,loops[chosen])
    yaw=float(np.degrees(np.arctan2(eye[4],eye[3])))
    p0=d.qpos.copy()
    (pen,)=np.flatnonzero(m.geom_bodyid==m.nbody-1)
    radius,half=m.geom_size[pen,:2]
    baseaxis=ev.axis
    record={}
    def observe(quat):
        axis=baseaxis(quat)
        if quat.ndim==2 and len(axis)==12001:
            # eval.py passes the quaternion view of its (time,7) trajectory.
            # If this API ever changes, fail rather than misreport hit times.
            path=quat.base
            assert path.shape==(12001,7) and np.array_equal(path[:,3:],quat)
            bottom=path[:,2]-np.abs(axis[:,2])*half-radius*np.linalg.norm(axis[:,:2],axis=1)
            hit=np.flatnonzero(bottom<=0)
            record['floor_s']=float(hit[0]/200) if len(hit) else ''
            record['last10_signed']=net(axis[-2001:]) if not len(hit) else ''
            record['first10_signed']=net(axis[:2001]) if not len(hit) or hit[0]>2000 else ''
            # Axial phase advance (directed pen), sampled once per cycle late in the run.
            if not len(hit):
                u=axis[6000:-192]
                v=axis[6192:]
                record['cycle_dot']=float((u*v).sum(1).mean())
            else:
                record['cycle_dot']=''
        return axis
    ev.axis=observe
    out=[]
    for k in range(lo,hi):
        record.clear()
        def order(obs):
            assert np.array_equal(obs,eye) and np.array_equal(p0,d.qpos)
            return [],loops[k]
        with patch.object(ev,"run_path",return_value={"play":order}):
            ok,turns=ev.evaluate(m,d,fr,root/"365b.py",seed,None)
        if not record or d.warning.number.any():
            raise RuntimeError((mode,seed,k,"inspect solver or observer"))
        assert not (ok and record["floor_s"]!='')
        out.append(dict(seed=seed,phase=k,chosen=chosen,relative=(k-chosen+24)%48-24,
                        yaw_deg=yaw,encoded_h=eye[2],passed=int(ok),turns=float(turns),**record))
    return out

def validate(rows,mode,start,n,out):
    assert len(rows)==48*n
    assert [(r["seed"],r["phase"]) for r in rows]==[(i,k) for i in range(start,start+n) for k in range(48)]
    by={(r['seed'],r['phase']):r for r in rows}
    checks=0
    if mode=="original":
        with (out/"paired.csv").open() as f:
            for r in csv.DictReader(f):
                seed=int(r['seed'])
                if r['mode'] not in paired.MODES[:5] or not start<=seed<start+n:
                    continue
                v=by[seed,KEYS[r['loop_sha256']]]
                assert int(r['passed'])==v['passed'] and float(r['turns'])==v['turns'],(r,v)
                if r['mode']=='baseline':assert v['chosen']==v['phase']
                checks+=1
        assert checks==n*5
    return checks

def main():
    global KEYS
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--mode',choices=['original','yaw'],default='original')
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--upstream',type=Path,default=Path('unitree'))
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    root=args.upstream
    paired.verify(root)
    _,_,KEYS=library(root)
    out=args.out
    mode=args.mode
    start,n=(845230,128) if mode=='original' else (0,24)
    if args.smoke:
        print(worker((root,mode,845239 if mode=='original' else 0,35,38)))
        return
    out.mkdir(exist_ok=True,parents=True)
    stem=out/('phase48' if mode=='original' else 'yaw48')
    pending=stem.with_suffix('.partial')
    jobs=[(root,mode,i,k,k+4) for i in range(start,start+n) for k in range(0,48,4)]
    rows=[]
    t=monotonic()
    with ProcessPoolExecutor(args.workers) as pool, pending.open('w',newline='') as f:
        for batch in pool.map(worker,jobs):
            if not rows:
                w=csv.DictWriter(f,fieldnames=list(batch[0]))
                w.writeheader()
            w.writerows(batch)
            rows.extend(batch)
            f.flush()
            if len(rows)%384==0:
                print(mode,len(rows),round(monotonic()-t,1),flush=True)
    checks=validate(rows,mode,start,n,out)
    path=stem.with_suffix('.csv')
    pending.replace(path)
    info=dict(mode=mode,first=start,n=n,checks=checks,passes=sum(r['passed'] for r in rows),
              selected=sum(r['passed'] for r in rows if r['chosen']==r['phase']),
              script=sha256(Path(__file__).read_bytes()).hexdigest(),data=sha256(path.read_bytes()).hexdigest(),
              elapsed_s=monotonic()-t,workers=args.workers,mujoco=mujoco.__version__,numpy=np.__version__)
    stem.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)
if __name__=='__main__':
    main()
