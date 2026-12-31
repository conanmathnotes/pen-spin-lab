"""Independent follow-up on servo gains and time per pose, sampled at 50 Hz."""
from stability import initial, sc, np, copy, set_gain, batch, score, sha, argparse

SETTINGS=((1.,1.),(.8,1.),(.8,.8),(1.,1.2),(1.2,1.2),(1.,.8))
WIDTHS=(5,6,7,8)
NEW=range(9234600,9234664)

def pace(m,start,fr,width):
    d=copy(start)
    poses=sc.cycle(('normal',))[::6]
    seq=poses[(np.arange(3000)//width)%8]
    path=np.empty((12001,7))
    path[0]=d.qpos[22:]
    n=width*4
    sc.advance(m,d,fr,seq[:width],path[1:n+1])
    gap=np.linalg.norm(d.qpos[:22]-poses[0])/np.sqrt(22)
    endpoints=sha(d.qpos)
    for i in range(width,3000,50):
        seg=path[1+i*4:1+(i+50)*4]
        sc.advance(m,d,fr,seq[i:i+50],seg)
        if seg[:,2].min()<.116 and sc.metrics(seg)[0]<len(seg):
            path=path[:1+(i+50)*4]
            break
    return dict(end8_error_deg=np.degrees(gap),end8_hash=endpoints,**score(path))

def trial(seed):
    m,start,fr,info=initial(seed)
    rows=[]
    if info['ready']:
        g0=m.actuator_gainprm[:,0].copy()
        b0=m.actuator_biasprm.copy()
        for p,v in SETTINGS:
            set_gain(m,g0,b0,p,v)
            for w in WIDTHS:
                obs=pace(m,start,fr,w)
                rows.append(dict(seed=seed,kp=p,kd=v,ms=20*w,**obs))
        set_gain(m,g0,b0,1.,1.)
    sc.prefix.cache_clear()
    return dict(pace_cohort=[info],pace=rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=20)
    args=ap.parse_args()
    batch('pace_run',trial,list(NEW),args.workers)
