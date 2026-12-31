"""5 ms measurements from one counter-rotation example for the editorial chart."""
from stability import ROOT, write, copy, np, follow, sc, sha, score, csv
from stability_impulse import states

def capture():
    seed=9315600
    with (ROOT/'spin.csv').open() as f:
        source={int(r['mult']):r for r in csv.DictReader(f)
                if int(r['seed'])==seed and r['pose']=='4'}
    data=[]
    for m,d,fr,pose,idx,state in states(seed):
        if pose!=4:continue
        for factor in (1,-1,0,2):
            ref=source[factor]
            assert state==ref['state']
            a=copy(d)
            a.qvel[25:]*=factor
            path=follow(m,a,fr,seconds=10,offset=idx)
            assert score(path)['motion_sha']==ref['motion_sha']
            axis=sc.assets()[-1].axis(path[:,3:])
            angle=np.unwrap(np.arctan2(axis[:,1],axis[:,0]))
            theta=np.degrees(angle-angle[0])
            for n in (20,60,120,240,480):
                assert abs(theta[n//5]-float(ref[f'deg_{n}ms']))<1e-8
            assert abs(theta[192]-float(ref['deg_cycle1']))<1e-8
            for i in range(193):
                data.append(dict(seed=seed,pose=pose,mult=factor,t_ms=5*i,yaw_deg=theta[i],
                                 x_mm=1000*path[i,0],y_mm=1000*path[i,1],z_mm=1000*path[i,2]))
    write(ROOT/'spin_detail.csv',data)
if __name__=='__main__':capture()
