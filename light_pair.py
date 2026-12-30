"""Capture the previously selected light push pair without changing v1."""
from pathlib import Path
from unittest.mock import patch
import csv
import numpy as np
import mujoco
from paired import evaluator, verify, scene

source=Path("unitree")
verify(source)
seed=845233
ev=evaluator(source)
with open("results/kick.csv") as f:
    rows={float(r["speed_mps"]):r for r in csv.DictReader(f) if int(r["seed"])==seed}

def capture(name,dv):
    m,d,friction=scene(source)
    pos=np.empty((12001,25,3))
    rot=np.empty((12001,25,4))
    q=np.empty((12001,29))
    step=mujoco.mj_step
    i=0
    def grab(model,data):
        nonlocal i
        if i==2000:
            assert abs(data.time-10.)<1e-8
            if dv:
                data.qvel[22]+=dv
        q[i]=data.qpos
        step(model,data)
        pos[i]=data.xpos
        rot[i]=data.xquat
        i+=1
    with patch.object(mujoco,'mj_step',grab):
        ok,turns=ev.evaluate(m,d,friction,source/"365b.py",seed,None)
    assert ok and i==12000 and turns==float(rows[dv]["turns"])
    mujoco.mj_forward(m,d)
    pos[i],rot[i],q[i]=d.xpos,d.xquat,d.qpos
    assert np.allclose(pos[:,24],q[:,22:25],atol=1e-9)
    ax=ev.axis(q[:,25:])
    v=ax[:,0]+1j*ax[:,1]
    cum=np.abs(np.r_[0,np.cumsum((v[:-1].conj()*v[1:]).imag)])/(2*np.pi)
    assert abs(cum[-1]-turns)<1e-9
    np.savez(name+'.npz',pos=pos,rot=rot,q=q,cum=cum,ids=np.zeros(0,dtype=int))
    print(name,turns)
    return q,ax

a,u=capture('light_ctrl',0.)
b,v=capture('light_push',.1)
assert np.array_equal(a[:2001],b[:2001])
i=11620
diff=1000*np.linalg.norm(a[i,22:25]-b[i,22:25])
deg=np.degrees(np.arccos(abs(u[i]@v[i])))
assert abs(float(rows[.1]["mm_50"])-diff)<1e-9 and abs(float(rows[.1]["deg_50"])-deg)<1e-9
print("58.10 s",diff,deg,a[i,22:25],b[i,22:25],u[i],v[i])
print("actual Y in mm",1000*np.array([a[i,22:25]+.115*u[i],b[i,22:25]+.115*v[i]]))
