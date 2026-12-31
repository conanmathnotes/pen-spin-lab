"""Third independent cohort. Restore joint feedback after a varying delay."""
from stability import mj, np, sc, copy, sha, score, initial, argparse, batch
from stability_feedback import execute

WAIT_MS=(0,20,60,120,240,480,960,1920,10000)
COHORT=range(9315600,9315664)

def restored(m,start,fr,ref,delay_ms,dv):
    assert delay_ms%20==0
    # Start at pose 3. Force deviations cancelled only until release.
    seq=sc.cycle(('normal',))[(np.arange(500)+18)%48]
    d=copy(start)
    d.qvel[22]+=dv
    path=np.empty((2001,7))
    path[0]=d.qpos[22:]
    a,b,s=fr
    diff=a-b
    n=delay_ms//5
    maxdiff=0.
    for i in range(n):
        d.ctrl[::2]=seq[i//4]+(d.qpos[:22]-ref[i,:22])
        d.ctrl[1::2]=d.qvel[:22]-ref[i,22:44]
        m.dof_frictionloss[:22]=b+diff*np.exp(-((d.qvel[:22]/s)**2))
        mj.mj_step(m,d)
        maxdiff=max(maxdiff,np.max(np.abs(d.actuator_force-ref[i,44:])))
        path[i+1]=d.qpos[22:]
    assert maxdiff<1e-10
    d.ctrl[1::2]=0.
    sc.advance(m,d,fr,seq[n//4:],path[n+1:])
    assert not d.warning.number.any()
    return score(path),maxdiff

def study(seed):
    m,d,fr,info=initial(seed)
    results=[]
    if info['ready']:
        sc.advance(m,d,fr,sc.cycle(('normal',))[:18],np.empty((72,7)))
        state=sha(np.r_[d.qpos,d.qvel,d.qacc_warmstart])
        _,ref,base,_=execute(m,d,fr,18,'normal',0.)
        for speed in (0.,.01,.1):
            for wait in (WAIT_MS if speed else (0,10000)):
                out,e=restored(m,d,fr,ref,wait,speed)
                if not speed:assert out==base
                results.append(dict(seed=seed,pose=3,state=state,delta_v=speed,
                                    wait_ms=wait,force_error=e,**out))
    sc.prefix.cache_clear()
    return dict(rescue_cohort=[info],rescue=results)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=20)
    opt=ap.parse_args()
    batch('rescue_run',study,list(COHORT),opt.workers)
