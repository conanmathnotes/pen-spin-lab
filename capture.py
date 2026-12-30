"""Capture real MuJoCo poses and the Unitree USD visuals in link space."""
import csv
import json
from pathlib import Path
from unittest.mock import patch
from runpy import run_path
from hashlib import sha256

from pxr import Usd, UsdGeom
import numpy as np
import mujoco

from paired import verify, scene, evaluator

src = Path('unitree')
verify(src)
ev = evaluator(src)
m,d,friction = scene(src)
usd = Path('dex5s_right_hand.usd')
assert sha256(usd.read_bytes()).hexdigest() == 'c1f1ad036fc641be49c5e4161d3d2f82ed47853f2d1d2cdcab68e98804571a92'
stage = Usd.Stage.Open(str(usd))
cache = UsdGeom.XformCache()
assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
assert UsdGeom.GetStageUpAxis(stage) == 'Z'
links = {m.body(i).name.split('_Links_')[-1]:i for i in range(1,24)}
ev.drop(m,d,845230)
verts, faces = [], []
num = 0
check = {}
vis = []
for p in stage.Traverse():
    path = str(p.GetPath())
    if '/Visuals/' not in path or not p.IsA(UsdGeom.Mesh):
        continue
    link_name = path.split('/')[3]
    link = stage.GetPrimAtPath('/Dex5sRightHand/Links/'+link_name)
    idx = links[link_name]
    xf = np.asarray(cache.GetLocalToWorldTransform(link))
    local = np.asarray(cache.GetLocalToWorldTransform(p)) @ np.linalg.inv(xf)
    check[idx] = (np.linalg.norm(d.xpos[1]+d.xmat[1].reshape(3,3) @ xf[3,:3]-d.xpos[idx]),
                  np.max(abs(d.xmat[1].reshape(3,3) @ xf[:3,:3].T-d.xmat[idx].reshape(3,3))))
    mesh = UsdGeom.Mesh(p)
    points = np.asarray(mesh.GetPointsAttr().Get())@local[:3,:3]+local[3,:3]
    normals = np.asarray(mesh.GetNormalsAttr().Get())@np.linalg.inv(local[:3,:3]).T
    assert points.shape == normals.shape and set(mesh.GetFaceVertexCountsAttr().Get()) == {3}
    triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
    if mesh.GetOrientationAttr().Get()=='leftHanded':
        triangles = triangles[:,::-1]
    style = 1 if "silicone" in path or "imu" in path else 0
    verts.append(np.column_stack([points,normals,np.full(len(points),idx),np.full(len(points),style)]))
    faces.append(triangles+num)
    num += len(points)
    vis.append((path,idx,len(points),len(triangles)))
assert set(check)==set(range(1,24))
print('alignment max',np.max(list(check.values()),axis=0),'visuals',len(vis),'vertices',num,'faces',sum(x[3] for x in vis),flush=True)
print('palm',[(k,v) for k,v in check.items() if max(v)>1e-4])
np.savez('visuals.npz',v=np.concatenate(verts).astype('f4'),f=np.concatenate(faces).astype('u4'))
audit=dict(link_errors=check,visuals=vis,trials={})
play=run_path(str(src/'365b.py'))['play']
poses=play([0,0,0,1,0,0])[1]
# Invert the phase at this synthetic input, so a displayed index follows upstream order.
byid={int((18.299+i)%48//6):row for i,row in enumerate(poses)}
assert len(byid)==8
for name,seed,donor,kick in [('main',845230,None,0),('wrong',845230,845267,0),
                             ('normal',845243,None,0),('push',845243,None,.5)]:
    m,d,friction=scene(src)
    other = ev.drop(m,d,donor or seed)
    a,loop=play(other)
    pos=np.empty((12001,25,3)); rot=np.empty((12001,25,4));q=np.empty((12001,29))
    ids=[]
    n=0
    first=None
    step=mujoco.mj_step
    def trace(model,data):
        global n, first
        if n==2000 and kick:
            data.qvel[22]+=kick
        if n%4==0:
            ids.append(next(k for k,v in byid.items() if np.array_equal(v,data.ctrl[::2])))
        q[n]=data.qpos
        step(model,data)
        pos[n]=data.xpos
        rot[n]=data.xquat
        if first is None and any(24 in model.geom_bodyid[g] and 0 not in model.geom_bodyid[g] for g in data.contact.geom):
            first=n/200
        n+=1
    with patch.object(mujoco,'mj_step',trace),patch.object(ev,'run_path',return_value={'play':lambda eye:(a,loop)}):
        ok, turns=ev.evaluate(m,d,friction,src/'365b.py',seed,None)
    assert n==12000
    mujoco.mj_forward(m,d)
    q[n]=d.qpos
    pos[n]=d.xpos
    rot[n]=d.xquat
    assert np.allclose(pos[:,24],q[:,22:25],atol=1e-9)
    axis=ev.axis(q[:,25:])
    bottom=q[:,24]-.008*np.sqrt(np.maximum(0,1-axis[:,2]**2))-.115*abs(axis[:,2])
    floor=np.flatnonzero(bottom<=0)
    end=int(floor[0]) if len(floor) else len(q)
    line=axis[:end,0]+1j*axis[:end,1]
    cum=np.abs(np.r_[0,np.cumsum((line[:-1].conj()*line[1:]).imag)])/(2*np.pi)
    cum=np.pad(cum,(0,len(q)-len(cum)),mode='edge')
    assert abs(cum[-1]-turns)<1e-9
    with open('results/kick.csv' if kick else 'results/paired.csv') as f:
        row=next(r for r in csv.DictReader(f) if int(r["seed"])==seed and
                 (float(r['speed_mps'])==kick if kick else r['mode']==('swapped' if donor else 'baseline')))
    assert int(row['passed'])==int(ok) and float(row['turns'])==turns
    np.savez(name+'.npz',pos=pos,rot=rot,q=q,cum=cum,ids=ids)
    audit['trials'][name]=dict(seed=seed,donor=donor,dv=kick,passed=bool(ok),turns=turns,
        touch=first,floor=end/200 if len(floor) else None)
    print(name,audit['trials'][name],flush=True)
    if name=='main':
        ends=np.vstack([q[:,22:25]+.115*axis,q[:,22:25]-.115*axis])
        print('xyz ends',ends.min(0),ends.max(0),'rest',q[300:,22:25].mean(0))
        for v in [[.4,.65,1.45],[.65,-.45,1.65],[.1,1,1.6],[.4,.5,2.1]]:
            z=v/np.linalg.norm(v)
            x=np.cross([0,0,1],z);x/=np.linalg.norm(x)
            y=np.cross(z,x)
            xy=(ends-[-.092,0,.138])@np.array([x,y]).T
            print('view',v,xy.min(0),xy.max(0))
Path('asset-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
