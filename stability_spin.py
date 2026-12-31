"""Erase, double or reverse only the pen's angular velocity, not its COM velocity."""
from stability import follow, argparse, batch, np, sc, copy, score
from stability_impulse import states
from stability_rescue import COHORT
from phase48 import net

def spin(seed):
    rows=[]
    for m,d,fr,pose,offset,state in states(seed):
        omega=float(np.linalg.norm(d.qvel[25:]))
        for mult in (1,0,-1,2):
            c=copy(d)
            c.qvel[25:]*=mult
            assert np.array_equal(d.qvel[:25],c.qvel[:25])
            assert np.array_equal(d.qpos,c.qpos)
            path=follow(m,c,fr,seconds=10,offset=offset)
            stop,_,u=sc.metrics(path)
            obs=score(path)
            heading=np.unwrap(np.arctan2(u[:,1],u[:,0]))
            z=np.hypot(u[:,0],u[:,1])
            extra={}
            for t in (4,12,24,48,96):
                extra[f'deg_{5*t}ms']=np.degrees(heading[t]-heading[0]) if t<stop else ''
            for n in range(1,11):
                a,b=(n-1)*192,n*192
                extra[f'deg_cycle{n}']=np.degrees(heading[b]-heading[a]) if b<stop else ''
                extra[f'net_cycle{n}']=net(u[a:b+1]) if b<stop else ''
                extra[f'xymin_cycle{n}']=float(np.min(z[a:b+1])) if b<stop else ''
            rows.append(dict(seed=seed,pose=pose,state=state,mult=mult,before_rad_s=omega,**obs,**extra))
    return dict(spin=rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=20)
    options=ap.parse_args()
    batch('spin_run',spin,list(COHORT),options.workers)
