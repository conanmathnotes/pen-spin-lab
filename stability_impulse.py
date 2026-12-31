"""Timing, orientation and impulse responses in the EP07 simulation."""
from stability import (sc, np, mj, copy, sha, initial, FRESH, HZ, SLOTS, batch,
                       follow, score, argparse, ROOT)
from phase48 import net
import csv

SAMPLES = (4,12,24,48,96,192,384,768)
AXES = ('axial','cross','up','spin')
GROUPS = ['ground','palm'] + ['index']*4 + ['little']*5 + ['middle']*4 + ['ring']*4 + ['thumb']*5
Z = np.array([0.,0.,1.])
def states(seed):
    m,d,fr,info=initial(seed)
    if info['ready']:
        seq=sc.cycle(('normal',))
        for i,pose in enumerate(SLOTS):
            yield m,d,fr,pose,6*i,sha(np.r_[d.qpos,d.qvel,d.qacc_warmstart])
            sc.advance(m,d,fr,seq[6*i:6*i+6],np.empty((24,7)))
    sc.prefix.cache_clear()

def make_kick(d,mode,amount):
    # MuJoCo free-joint linear velocity is world-frame, angular velocity is local.
    mat=np.empty(9)
    mj.mju_quat2Mat(mat,d.qpos[25:])
    R=mat.reshape(3,3)
    v=R[:,0].copy()
    v[2]=0
    v/=np.linalg.norm(v)
    if mode=='cross':v=np.cross(Z,v)
    if mode=='up':v=Z
    if mode=='spin':
        d.qvel[25:]+=R.T@Z*amount
        return Z
    d.qvel[22:25]+=amount*v
    return v

def contact(d,m):
    # Sum signed, world-frame pen impulses. Validate normal+tangent against
    # the independently integrated free-body momentum, not just magnitudes.
    out=np.zeros((2,3))
    fingers=set()
    f=np.empty(6)
    for i,con in enumerate(d.contact):
        a,b=m.geom_bodyid[con.geom]
        if a!=24 and b!=24:continue
        mj.mj_contactForce(m,d,i,f)
        if f[0]<=0:continue
        fingers.add(GROUPS[b if a==24 else a])
        mat=con.frame.reshape(3,3)
        sign=1 if b==24 else -1
        out[0]+=sign*mat[0]*f[0]
        out[1]+=sign*(mat[1:].T@f[1:3])
    return out/HZ,tuple(sorted(fingers))

def shot(m,start,fr,offset,mode,speed):
    d=copy(start)
    vec=make_kick(d,mode,speed)
    static,dyn,scale=fr
    diff=static-dyn
    seq=sc.cycle(('normal',))[(offset+np.arange(192))%48]
    path=np.empty((769,7))
    path[0]=d.qpos[22:]
    cur=np.zeros((2,3))
    cum=[]
    labels=[]
    speedlog=[]
    fingerlog=[]
    err=0.
    for i in range(24):
        if i%4==0:d.ctrl[::2]=seq[i//4]
        m.dof_frictionloss[:22]=dyn+diff*np.exp(-((d.qvel[:22]/scale)**2))
        old=d.qvel[22:25].copy()
        mj.mj_step(m,d)
        path[i+1]=d.qpos[22:]
        forces,touches=contact(d,m)
        cur+=forces
        labels.append(touches)
        expected=m.body_mass[-1]*(d.qvel[22:25]-old-m.opt.gravity/HZ)
        err=max(err,np.max(np.abs(forces.sum(axis=0)-expected)))
        if i+1 in SAMPLES:
            cum.append(cur.copy())
            speedlog.append(d.qvel[22:25].copy())
            fingerlog.append(d.qpos[:22].copy())
    assert err<1e-7,err
    for t0,t in zip(SAMPLES[2:],SAMPLES[3:]):
        sc.advance(m,d,fr,seq[t0//4:t//4],path[t0+1:t+1])
        speedlog.append(d.qvel[22:25].copy())
        fingerlog.append(d.qpos[:22].copy())
    end,turns,u=sc.metrics(path)
    a=u[list(SAMPLES)]
    return dict(axis=a,xyz=path[list(SAMPLES),:3],v=np.array(speedlog),q=np.array(fingerlog),
                imp=np.array(cum),touched=labels,unit=vec,err=err,end=end,turns=abs(turns),
                yaw=np.unwrap(np.arctan2(u[:,1],u[:,0]))[list(SAMPLES)],sha=sha(path))

def responses(seed):
    rows=[]
    phase=[]
    for m,start,fr,pose,offset,state in states(seed):
        ref=shot(m,start,fr,offset,'axial',0.)
        phase.append(dict(seed=seed,pose=pose,at=start.time,state=state,ref=ref['sha'],
                          active_end=ref['end'],base_contacts='|'.join(ref['touched'][0]),
                          no_load_ms=sum(not x for x in ref['touched'])*5))
        for mode in AXES:
            for sign in (-1,1):
                speed=sign*(1.0 if mode=='spin' else .10)
                p=shot(m,start,fr,offset,mode,speed)
                dv=(p['v']-ref['v'])@p['unit']
                dx=(p['xyz']-ref['xyz'])@p['unit']
                dp=np.linalg.norm(p['xyz']-ref['xyz'],axis=1)
                yaw=p['yaw']-ref['yaw']
                dq=np.max(np.abs(p['q']-ref['q']),axis=1)
                impulse=(p['imp']-ref['imp'])@p['unit']
                if mode!='spin':
                    np.testing.assert_allclose(impulse.sum(axis=1),m.body_mass[-1]*(dv[:3]-speed),
                                               rtol=0,atol=1e-7)
                diff=next((5*i for i,(a,b) in enumerate(zip(p['touched'],ref['touched'])) if a!=b),'')
                row=dict(seed=seed,pose=pose,mode=mode,speed=speed,state=state,
                         last_step=min(p['end'],ref['end'])-1,contact_change_ms=diff,
                         momentum_error=max(ref['err'],p['err']),turns=p['turns'],base_turns=ref['turns'])
                for k,end in enumerate(SAMPLES):
                    t=end*5
                    row[f'mm{t}']=dp[k]*1000
                    row[f'yaw{t}']=np.degrees(yaw[k])
                    row[f'joint{t}']=np.degrees(dq[k])
                    if mode!='spin':
                        row[f'dx{t}']=dx[k]*1000
                        row[f'dv{t}']=dv[k]
                        if k<3:
                            row[f'normal{t}']=impulse[k,0]*1000
                            row[f'tangent{t}']=impulse[k,1]*1000
                    else:
                        row[f'dx{t}']=row[f'dv{t}']=''
                        if k<3:row[f'normal{t}']=row[f'tangent{t}']=''
                rows.append(row)
    return dict(response=rows,phase_ref=phase)

def sweep(seed):
    rows=[]
    for m,start,fr,pose,offset,state in states(seed):
        for axis,v in [('base',0.)]+[(a,s*f) for a in ('X','Y') for f in (.1,.5,1.,2.) for s in (-1,1)]:
            d=copy(start)
            if v:d.qvel[22+int(axis=='Y')]+=v
            x=score(follow(m,d,fr,seconds=10,offset=offset))
            rows.append(dict(seed=seed,pose=pose,state=state,axis=axis,speed=v,**x))
    return dict(sweep=rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['response','sweep'])
    parser.add_argument('--workers',type=int,default=20)
    args=parser.parse_args()
    if args.mode=='response':
        batch('responses_run',responses,list(FRESH),args.workers)
    else:
        with (ROOT/'cohort.csv').open() as f:
            chosen=[int(r['seed']) for r in csv.DictReader(f) if int(r['ready'])][:48]
        assert len(chosen)==48
        batch('sweep_run',sweep,chosen,args.workers)
