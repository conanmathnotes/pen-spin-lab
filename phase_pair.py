"""Recover joint, object and contact histories for the one-tick counterexample."""
from pathlib import Path
from unittest.mock import patch
import csv
import json
import numpy as np
import mujoco
import paired
from phase48 import library

def capture(seed,k,ref):
    src=Path('unitree')
    ev=paired.evaluator(src)
    m,d,fr=paired.scene(src)
    _,loops,_=library(src)
    assert m.nbody==25 and m.opt.timestep==.005
    xy=np.empty((12001,25,3))
    rot=np.empty((12001,25,4))
    poses=np.empty((12001,29))
    order=[((i+k)%48)//6 for i in range(3000)]
    orig=mujoco.mj_step
    n=0
    events=[]
    last=[]
    def observe(model,data):
        nonlocal n,last
        assert np.array_equal(data.ctrl[::2],loops[k][(n//4)%48])
        poses[n]=data.qpos
        orig(model,data)
        xy[n]=data.xpos
        rot[n]=data.xquat
        if n<=400:
            active=set()
            for geom,dist in zip(data.contact.geom,data.contact.dist):
                b=model.geom_bodyid[geom]
                if dist<=0 and 24 in b and 0 not in b:
                    active.add(m.body(int(b.sum()-24)).name.split('_Links_')[-1])
            if sorted(active)!=last:
                last=sorted(active)
                events.append([n/200,last])
        n+=1
    with patch.object(mujoco,'mj_step',observe),patch.object(ev,'run_path',return_value={'play':lambda eye:([],loops[k])}):
        ok,turns=ev.evaluate(m,d,fr,src/'365b.py',seed,None)
    assert n==12000 and bool(int(ref['passed']))==ok and float(ref['turns'])==turns
    mujoco.mj_forward(m,d)
    xy[n],rot[n],poses[n]=d.xpos,d.xquat,d.qpos
    assert np.allclose(xy[:,24],poses[:,22:25],atol=1e-9)
    axis=ev.axis(poses[:,25:])
    z=axis[:,2]
    low=poses[:,24]-.008*np.sqrt(np.maximum(0.,1.-z*z))-.115*np.abs(z)
    floor=np.flatnonzero(low<=0)
    end=int(floor[0]) if len(floor) else len(low)
    hit=end/200 if len(floor) else None
    assert (float(ref['floor_s']) if ref['floor_s'] else None)==hit
    v=axis[:end,0]+1j*axis[:end,1]
    cum=abs(np.r_[0,np.cumsum((v[:-1].conj()*v[1:]).imag)])/(2*np.pi)
    cum=np.pad(cum,(0,len(poses)-len(cum)),mode='edge')
    assert abs(cum[-1]-turns)<1.e-8
    np.savez('phase'+str(k)+'.npz',pos=xy,rot=rot,q=poses,cum=cum,ids=order)
    return dict(seed=seed,phase=k,change=(6-k%6)*.02,first_touch=events[0][0],
                passed=ok,turns=float(turns),floor=hit,first_two_seconds=events),poses

if __name__=='__main__':
    seed=845239
    paired.verify(Path('unitree'))
    with open('results/phase48.csv') as f:
        ref={int(r['phase']):r for r in csv.DictReader(f) if int(r['seed'])==seed}
    assert ref[36]['chosen']=='36'
    left,u=capture(seed,36,ref[36])
    right,v=capture(seed,37,ref[37])
    first=int(np.flatnonzero(np.any(u!=v,axis=1))[0])/200
    pen=int(np.flatnonzero(np.any(u[:,22:]!=v[:,22:],axis=1))[0])/200
    assert first>.099 and not left['passed'] and right['passed']
    data=dict(state_first_diff=first,pen_first_diff=pen,trials=[left,right])
    Path('results/phase_pair.json').write_text(json.dumps(data,indent=2)+'\n')
    print(first,pen)
    for t in data['trials']:
        print({k:v for k,v in t.items() if k!='first_two_seconds'},t['first_two_seconds'][:3])
