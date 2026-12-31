"""Keep the no-kick orbit while removing the servo response to deviations.

Simulation-only counterfactuals. A stored unpushed joint trace is NOT given
to Weng's controller. At each 5 ms step the intervention changes the target
inputs to cancel a specified part of the servo's departure from the nominal
pre-integration actuator force. Mechanics, implicit integrator, joint limits,
joint passive damping, friction and contact solver remain active.
"""
import csv
import numpy as np
import mujoco as mj
from stability import sc, sha, copy, score, batch, initial, ROOT, argparse, follow
from stability_impulse import states

# Multipliers on deviations, not on the original actuator gains.
MODES={'normal':(1.,1.),'halfP':(.5,1.),'halfD':(1.,.5),'halfPD':(.5,.5),
       'noP':(0.,1.),'noD':(1.,0.),'noPD':(0.,0.),'replay':(1.,1.)}

def execute(m,state,fr,offset,mode,kick,ref=None,seconds=10):
    n=seconds*200
    seq=sc.cycle(('normal',))[(np.arange(seconds*50)+offset)%48]
    kp,kd=MODES[mode]
    d=copy(state)
    d.qvel[22]+=kick
    static,dyn,speed=fr
    diff=static-dyn
    q=d.qpos[:22]
    v=d.qvel[:22]
    u=d.ctrl[::2]
    w=d.ctrl[1::2]
    path=np.empty((n+1,7))
    path[0]=d.qpos[22:]
    record=ref is None
    nominal=np.empty((n,88)) if record else ref
    max_force_diff=0.
    for i in range(n):
        target=seq[i//4]
        if record:
            nominal[i,:22]=q
            nominal[i,22:44]=v
        if mode=='replay':
            # This is a discrete reset. Contacts are still solved dynamically
            # within each 5 ms step. No reset of the pen is ever performed.
            q[:]=nominal[i,:22]
            v[:]=nominal[i,22:44]
        if kp!=1.:
            u[:]=target+(1.-kp)*(q-nominal[i,:22])
        else:
            u[:]=target
        if kd!=1.:
            w[:]=(1.-kd)*(v-nominal[i,22:44])
        m.dof_frictionloss[:22]=dyn+diff*np.exp(-((v/speed)**2))
        mj.mj_step(m,d)
        if record:nominal[i,44:]=d.actuator_force
        if mode=='noPD':
            max_force_diff=max(max_force_diff,float(np.max(np.abs(d.actuator_force-nominal[i,44:]))))
        path[i+1]=d.qpos[22:]
        if not record and d.qpos[24]<0: # allow recording full nominal states
            break
    assert not d.warning.number.any()
    assert max_force_diff<1e-10, max_force_diff
    path=path[:i+2]
    values=score(path)
    assert len(path)==n+1 or values['floor_s']!=''
    return path,nominal,values,max_force_diff

def test(seed):
    rows=[]
    for m,d,fr,pose,offset,state in states(seed):
        if pose not in (8,4):continue
        refpath,ref,base,_=execute(m,d,fr,offset,'normal',0.)
        assert np.array_equal(refpath[:2],follow(m,d,fr,seconds=1,offset=offset)[:2])
        for mode in MODES:
            for kick in (0.,.10,-.10):
                path,_,values,err=execute(m,d,fr,offset,mode,kick,ref)
                if not kick:
                    assert np.array_equal(path,refpath[:len(path)]) and values==base
                rows.append(dict(seed=seed,pose=pose,state=state,mode=mode,kick=kick,
                             nominal_hash=base['motion_sha'],pre_force_error=err if mode=='noPD' else '',
                             **values))
    return dict(feedback=rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=20)
    args=ap.parse_args()
    with (ROOT/'cohort.csv').open() as f:
        jobs=[int(r['seed']) for r in csv.DictReader(f) if int(r['ready'])]
    batch('feedback_run',test,jobs,args.workers)
