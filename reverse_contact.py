"""EP07: why a reversed target list need not reverse the spin.

Trace the opening drop (#845230), phase 36. At first active index/pen
contact, replay the same 5 ms step from a copy, skipping ONLY that pair.
The branch is a diagnostic, not a proposed new policy. No pose data stored.
"""
import argparse
import csv
import json
from copy import copy
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

import sixscreen as sc
import paired
from phase48 import digest
from reverse_drop import schedules, measure

SEED, PHASE = 845230, 36
NAMES = ('palm','little','thumb','index','middle','ring')
H = .005


def describe(d, y0):
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, d.qpos[25:])
    R = mat.reshape(3,3)
    u = R[:,0]
    v = np.cross(R@d.qvel[25:],u)
    speed = (u[0]*v[1]-u[1]*v[0])/np.dot(u[:2],u[:2])
    return dict(yaw_deg=float((np.degrees(np.arctan2(u[1],u[0]))-y0+180)%360-180),
                yaw_rad_s=float(speed), horizontal=float(np.linalg.norm(u[:2])))


def touches(m,d):
    """Return loaded contacts and the other geometric pairs for the sham check."""
    f = np.empty(6)
    names, pairs = set(), []
    for j,c in enumerate(d.contact):
        pair = tuple(sorted(map(int,c.geom)))
        x,y = sorted(map(int,m.geom_bodyid[c.geom]))
        if y == m.nbody-1:
            body = m.body(x).name
            name = next((s for s in NAMES if 'right_'+s+'_' in body), 'other')
            mj.mj_contactForce(m,d,j,f)
            if f[0] > 0:
                names.add(name)
            if name == 'index':
                continue
        pairs.append(pair)
    return sorted(names), sorted(pairs)


def branch(m,pre,actual,y0):
    """Check collision masks with a sham before testing an omitted collision."""
    assert m.npair == 0 and mj.get_mjcb_contactfilter() is None
    g = m.geom_bodyid
    masks = [(int(a),int(b)) for a,b in zip(m.geom_contype,m.geom_conaffinity)]
    finger = {i for i in range(m.nbody) if 'right_index_' in m.body(i).name}
    assert len(finger)==4
    pen = m.nbody-1
    result = {}
    for omit in (False,True):
        def filt(model,data,i,j):
            if omit and ((g[i]==pen and g[j] in finger) or (g[j]==pen and g[i] in finger)):
                return 1
            a,b = masks[i]
            c,e = masks[j]
            return int(not ((a & e) or (c & b)))
        alt = copy(pre)
        mj.set_mjcb_contactfilter(filt)
        try:
            mj.mj_step(m,alt)
        finally:
            mj.set_mjcb_contactfilter(None)
        assert not alt.warning.number.any()
        assert touches(m,alt)[1]==touches(m,actual)[1]
        if not omit:
            for field in ('qpos','qvel','ctrl'):
                assert np.array_equal(getattr(actual,field),getattr(alt,field)), field
        else:
            assert 'index' not in touches(m,alt)[0]
        result['without_index' if omit else 'normal'] = dict(
            **describe(alt,y0),contacts=touches(m,alt)[0])
    assert result['normal']['yaw_rad_s'] < 0 < result['without_index']['yaw_rad_s']
    return result


def trace(mode,ref):
    play,loops,keys,_,ev = sc.assets()
    m,d,(a,b,s) = paired.scene(sc.ROOT)
    assert m.opt.timestep == H and m.nq==29 and m.nv==28
    m.dof_frictionloss[:22] = a
    eye = ev.drop(m,d,SEED)
    assert keys[digest(play(eye)[1])] == PHASE and not np.any(d.qvel)
    commands = (loops if mode=='forward' else schedules(loops))[PHASE]
    y0 = describe(d,0.)['yaw_deg']
    events = {}
    rows, path = [], [d.qpos[22:].copy()]
    intervention = None
    for j in range(184):
        d.ctrl[::2] = commands[(j//4)%48]
        m.dof_frictionloss[:22] = b+(a-b)*np.exp(-((d.qvel[:22]/s)**2))
        pre = copy(d) if intervention is None else None
        mj.mj_step(m,d)
        assert not d.warning.number.any()
        path.append(d.qpos[22:].copy())
        active,_ = touches(m,d)
        for name in active:
            events.setdefault(name,5*(j+1))
        rows.append(dict(mode=mode,end_ms=5*(j+1),contacts='|'.join(active),**describe(d,y0)))
        if intervention is None and 'index' in active:
            intervention = dict(start_ms=5*j,end_ms=5*(j+1),before=describe(pre,y0),
                                **branch(m,pre,d,y0))
            assert intervention['before']['yaw_rad_s']>0
    assert list(events)[:3] == ['little','thumb','index']
    assert min(r['horizontal'] for r in rows[:events['index']//5])>.95
    (pen,) = np.flatnonzero(m.geom_bodyid==m.nbody-1)
    end,score,_ = measure(np.array(path),ev.axis,*m.geom_size[pen,:2])
    if mode=='reverse':
        with (ref/'reverse_drop.csv').open(encoding='utf-8-sig') as f:
            original = next(r for r in csv.DictReader(f) if int(r['seed'])==SEED and int(r['phase'])==PHASE)
        assert end==184 and end/200==float(original['floor_s'])
        assert abs(score-float(original['signed_turns']))<1e-9
    else:
        assert end == len(path)
    return rows, dict(first_loaded_step_end_ms=events,first_index=intervention,
                      floor_s=end/200 if end<len(path) else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reference',type=Path,default=Path('evidence'))
    p.add_argument('--out',type=Path,default=Path('results'))
    opt = p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    table = opt.out/'reverse_contact.csv'
    summary = table.with_suffix('.json')
    if table.exists() or summary.exists():
        raise FileExistsError('Use a fresh output folder')
    rows = []
    info = dict(seed=SEED,phase=PHASE,mujoco=mj.__version__,numpy=np.__version__,
                script=sha256(Path(__file__).read_bytes()).hexdigest())
    for mode in ('forward','reverse'):
        r,info[mode] = trace(mode,opt.reference)
        rows.extend(r)
    with table.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    info['data'] = sha256(table.read_bytes()).hexdigest()
    summary.write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))


if __name__=='__main__':
    main()
