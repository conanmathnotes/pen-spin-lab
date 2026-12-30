"""Record the actual last 8 s of a one-hour run, plus a late fall.
Restart from release with the unmodified policy. Never tile a cycle.
"""
import csv,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco
import paired

def record(seed,limit,begin,stop,ref):
    src=Path('unitree')
    ev=paired.evaluator(src)
    ev.TICKS=limit*50
    m,d,fr=paired.scene(src)
    n=0
    a=begin*200
    b=stop*200
    assert a<b and b<=limit*200 and b-a<12000
    xy=np.zeros((12001,25,3))
    rot=np.zeros((12001,25,4))
    step=mujoco.mj_step
    origaxis=ev.axis
    values={}
    def trace(model,data):
        nonlocal n
        step(model,data)
        if a<=n<=b:
            xy[n-a]=data.xpos
            rot[n-a]=data.xquat
        n+=1
    def observe(quat):
        u=origaxis(quat)
        if u.ndim!=2:return u
        path=quat.base
        if b==limit*200:
            mujoco.mj_forward(m,d)
            xy[b-a],rot[b-a]=d.xpos,d.xquat
        assert np.allclose(xy[:b-a+1,24],path[a:b+1,:3],atol=1e-9)
        z=u[:,2]
        hit=np.flatnonzero(path[:,2]-.008*np.sqrt(np.maximum(0,1-z*z))-.115*abs(z)<=0)
        end=int(hit[0]) if len(hit) else len(path)
        v=u[:end,0]+1j*u[:end,1]
        score=abs(np.r_[0,np.cumsum((v[:-1].conj()*v[1:]).imag)])/(2*np.pi)
        values['floor']=float(end/200) if len(hit) else None
        values['curve']=score[np.minimum(np.arange(a,a+12001),end-1)]
        return u
    ev.axis=observe
    with patch.object(mujoco,'mj_step',trace):
        ok,turns=ev.evaluate(m,d,fr,src/'365b.py',seed,None)
    assert n==limit*200 and bool(int(ref['passed']))==ok
    assert float(ref['turns'])==turns and abs(values['curve'][b-a]-turns)<1.e-7
    assert (float(ref['floor_s']) if ref['floor_s'] else None)==values['floor']
    xy[b-a+1:]=xy[b-a]
    rot[b-a+1:]=rot[b-a]
    k=int(ref['phase'])
    np.savez('end'+str(seed)+'.npz',pos=xy,rot=rot,cum=values['curve'],ids=((k+begin*50+np.arange(3000))%48)//6)
    return dict(seed=seed,duration_s=limit,begin=begin,stop=stop,passed=ok,turns=turns,floor=values['floor'])

if __name__=='__main__':
    paired.verify(Path('unitree'))
    with open('results/long.csv') as f:
        ref={(int(r['seed']),int(r['seconds'])):r for r in csv.DictReader(f)}
    out=[]
    for s,t,start,end in [(845233,600,323,328),(845230,3600,3592,3600)]:
        out.append(record(s,t,start,end,ref[s,t]))
        print(out[-1],flush=True)
    Path('results/endings.json').write_text(json.dumps(out,indent=2)+'\n')
