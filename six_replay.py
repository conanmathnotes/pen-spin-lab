"""Independent full-hour replay using the upstream evaluator from release.
Save complete per-10s counts, short scene windows and exact input checksum,
never the upstream target table or assets. The adjacent hold and original
branches for the lift example both start at a natural drop.
"""
import argparse,hashlib,json,csv
from unittest.mock import patch
from pathlib import Path
from copy import copy
import numpy as np
import mujoco
import paired,sixscreen as sc
from phase48 import digest,net
from tune_six import cycle,OUT
from slot_probe import slot
ROOT=Path('unitree')
def record(name,holdout=False):
    entry=json.loads((OUT/(name+'.json')).read_text())
    idx,spec=entry['chosen']
    if holdout:
        with (OUT/(name+'_confirm.csv')).open() as f:
            r=next(row for row in csv.DictReader(f) if row['active']=='1' and row['arm']=='D')
        expected=float(r['net'])
    else:
        with (OUT/(name+'h.csv')).open() as f:
            r=next(row for row in csv.DictReader(f) if int(row['id'])==idx and int(row['ok']))
        expected=float(r['turns'])
    seed=int(r['seed'])
    play,loops,keys,p,ev=sc.assets()
    m,d,fr=paired.scene(ROOT)
    m.dof_frictionloss[:22]=fr[0]
    eye=ev.drop(m,d,seed)
    k=keys[digest(play(eye)[1])]
    cut=500+(42-k-500)%48
    seq=cycle(spec)
    assert np.array_equal(seq[:6],seq[-6:]) and np.array_equal(seq[30:36],seq[36:42])
    intro=loops[k][np.arange(cut)%48]
    assert len(np.unique(seq,axis=0))==6 and hashlib.sha256(seq.tobytes()).hexdigest()==entry['loop_sha']
    ev.TICKS=180000+cut
    traj={}
    def control(obs):
        assert np.array_equal(eye,obs)
        return intro,seq
    axis=ev.axis
    def observer(q):
        if q.ndim==2:traj['q']=q.base
        return axis(q)
    ev.axis=observer
    realstep=mujoco.mj_step
    win=[(cut*4-200,cut*4+800),(cut*4+718600,cut*4+720000)]
    data={}
    for i,(a,b) in enumerate(win):
        data['pos'+str(i)]=np.empty((b-a+2,25,3))
        data['rot'+str(i)]=np.empty((b-a+2,25,4))
    now=0
    def step(m,d):
        nonlocal now
        realstep(m,d)
        if now<win[0][1]+2 or now>=win[1][0]:
            i=0 if now<win[0][1]+2 else 1
            a,b=win[i]
            if a<=now<b+2:
                data['pos'+str(i)][now-a]=d.xpos
                data['rot'+str(i)][now-a]=d.xquat
        now+=1
    with patch.object(ev,'run_path',return_value={'play':control}),patch.object(mujoco,'mj_step',step):
        ok,total=ev.evaluate(m,d,fr,ROOT/'365b.py',seed,None)
    ev.axis=axis
    assert ok and now==4*ev.TICKS and not d.warning.number.any()
    q=traj['q']
    end=copy(d)
    mujoco.mj_forward(m,end)
    data['pos1'][-2:]=end.xpos
    data['rot1'][-2:]=end.xquat
    for i,(a,b) in enumerate(win):
        assert np.isfinite(data['pos'+str(i)]).all() and np.isfinite(data['rot'+str(i)]).all()
        assert np.allclose(data['pos'+str(i)][:-1,24],q[a:b+1,:3],atol=1e-10,rtol=0)
    u=axis(q[:,3:])
    w=u[cut*4:]
    assert len(w)==720001
    bins=[net(w[j:j+2001]) for j in range(0,720000,2000)]
    score=abs(net(w))
    assert len(bins)==360 and min(map(abs,bins))>=1 and abs(score-expected)<1e-7
    phase=np.degrees(np.diff(np.unwrap(np.angle(w[:,0]+1j*w[:,1]))[::192]))
    out=name+('_hold' if holdout else '_replay')
    file=Path(out+'.npz')
    series=np.imag((w[:-1,0]-1j*w[:-1,1])*(w[1:,0]+1j*w[1:,1]))/(2*np.pi)
    full=np.r_[0.,np.cumsum(series)]
    data['score0']=np.r_[np.zeros(200),abs(full[:801])]
    data['score1']=abs(full[-1401:])
    np.savez_compressed(file,**data)
    info=dict(seed=seed,candidate=idx,phase=k,cut=cut/50,passed=bool(ok),post_steps=len(w)-1,
              targets=len(np.unique(seq,axis=0)),loop_sha=entry['loop_sha'],post_turns=score,
              official_turns=total,seconds=ev.TICKS/50,cycle_median_deg=float(np.median(phase)),
              min10=min(map(abs,bins)),max10=max(map(abs,bins)),ten_second_bins=bins,
              prefix_sha=hashlib.sha256(q[:4*cut+1].tobytes()).hexdigest(),
              trajectory_sha=hashlib.sha256(q.tobytes()).hexdigest(),motion_sha=hashlib.sha256(file.read_bytes()).hexdigest())
    (OUT/(out+'.json')).write_text(json.dumps(info,indent=2)+'\n')
    print(out,{k:v for k,v in info.items() if k!='ten_second_bins'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='evo')
    p.add_argument('--holdout',action='store_true')
    a=p.parse_args()
    record(a.name,a.holdout)
