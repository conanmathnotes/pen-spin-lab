"""Hold out direction contrast, unmodified rechecks, and a free-flight example."""
from stability import (mj,np,sc,sha,copy,initial,follow,score,ROOT,net,batch,argparse,csv)
from stability_impulse import contact
from stability_pace import NEW

def direction(seed):
    m,d,fr,inf=initial(seed)
    rows=[]
    if inf['ready']:
        for off,pose in [(0,8),(30,5)]:
            if off:
                sc.advance(m,d,fr,sc.cycle(('normal',))[:off],np.empty((4*off,7)))
            start=sha(np.r_[d.qpos,d.qvel,d.qacc_warmstart])
            for amount in (0.,-1.,1.):
                a=copy(d)
                a.qvel[23]+=amount
                path=follow(m,a,fr,seconds=60,offset=off)
                info=score(path)
                first=score(path[:2001])
                rows.append(dict(seed=seed,pose=pose,vy=amount,state=start,cut_s=d.time,
                                 active10=first['active'],**info))
    sc.prefix.cache_clear()
    return dict(direction=rows)

def free_demo():
    # Same first illustration as v5. Start the kick in the previously identified gap.
    seed=845230
    play,loops,keys,_,ev=sc.assets()
    m,d,fr=sc.paired.scene(sc.ROOT)
    static,dyn,scale=fr
    m.dof_frictionloss[:22]=static
    eye=ev.drop(m,d,seed)
    table=np.array(play(eye)[1])
    assert sc.digest(table) in keys
    sc.advance(m,d,fr,table[np.arange(481)%48],np.empty((1924,7)))
    assert abs(d.time-9.62)<1e-8
    result=[]
    mass=m.body_mass[-1]
    for dv in [0.,.10,-.10]:
        y=copy(d)
        y.qvel[22]+=dv
        u0=y.qvel[22:25].copy()
        total=np.zeros((2,3))
        for j in range(100):
            t0=y.time
            y.ctrl[::2]=table[(481+j//4)%48]
            m.dof_frictionloss[:22]=dyn+(static-dyn)*np.exp(-((y.qvel[:22]/scale)**2))
            mj.mj_step(m,y)
            imp,who=contact(y,m)
            total+=imp
            delta=mass*(y.qvel[22:25]-u0-m.opt.gravity*(j+1)/200)
            assert np.max(np.abs(total.sum(axis=0)-delta))<1e-7
            result.append(dict(seed=seed,delta_v=dv,step_from_s=round(t0,4),
                               elapsed_ms=(j+1)*5,contacts='|'.join(who),x_mm=1000*y.qpos[22],
                               vx=y.qvel[22],normal_x_mNs=1000*total[0,0],
                               tangent_x_mNs=1000*total[1,0],actual_little2=y.qpos[7]))
    return result

def old_control_check(seed):
    m,d,fr,info=initial(seed)
    assert info['ready']
    with open('results/catch_check.csv') as f:
        cached=next(row for row in csv.DictReader(f) if int(row['seed'])==seed)
    assert info['prefix_sha']==cached['prefix_sha']
    tail=follow(m,d,fr)
    a=score(tail)
    with open('results/hour78.csv') as f:
        baseline=next(r for r in csv.DictReader(f) if int(r['seed'])==seed and r['poses']=='8')
    assert info['prefix_sha']==baseline['prefix_sha']
    pre=sc.prefix(seed)[-1]
    full=np.vstack([pre[:-1],tail])[:12001]
    _,turns,_=sc.metrics(full)
    assert abs(abs(turns)-float(baseline['first60']))<1e-8
    sc.prefix.cache_clear()
    return dict(seed=seed,checked_s=60,turns=abs(turns),archive=float(baseline['first60']),
                passed_after_cut=a['active'],prefix_sha=info['prefix_sha'])

if __name__=='__main__':
    from stability import write
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=20)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    write(ROOT/'flight.csv',free_demo())
    with open('results/catch_check.csv') as f:
        sample=[int(r['seed']) for r in csv.DictReader(f) if int(r['ready'])][:8]
    write(ROOT/'previous.csv',[old_control_check(i) for i in sample])
    if not args.smoke:batch('direction_run',direction,list(NEW),args.workers)
