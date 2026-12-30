"""Two post-hoc illustrations. Record only windows, always simulate from release.
Window A shows 8 outlasting 7; B shows 7 outlasting 8. Six = primary method.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from hashlib import sha256
import json,csv
import numpy as np
import mujoco,paired
from sixscreen import assets,advance,metrics,cycle
from sixvalidate import PRIMARY
from phase48 import net,digest

P=Path('results')
ROOT=Path('unitree')
A=1034219
B=1034203
CUTS=[(A,9,14),(A,73,78),(A,92,97),(B,469,474),(B,3606,3610)]

def record(job):
    seed,n,ref=job
    play,loops,keys,_,ev=assets()
    m,d,fr=paired.scene(ROOT)
    m.dof_frictionloss[:22]=fr[0]
    eye=ev.drop(m,d,seed)
    k=keys[digest(play(eye)[1])]
    cut=500+(42-k-500)%48
    when=float(ref['floor_s']) if ref['floor_s'] else 1.e9
    windows=[(i,j,l) for i,(s,j,l) in enumerate(CUTS) if s==seed and j<when]
    # Some tiles need only an already verified floor time.
    if not windows:
        assert seed==B and n==6
        return dict(seed=seed,poses=n,first_floor=when,segments=[],source='sixhour.csv')
    limit=max(b for i,a,b in windows)
    seq=cycle({8:('normal',),7:('seven',),6:PRIMARY}[n])
    assert len(np.unique(seq,axis=0))==n and cut/50==float(ref['cut_s'])
    controls=np.vstack((loops[k][np.arange(cut)%48],seq[np.arange(limit*50-cut)%48]))
    path=np.empty((limit*200+1,7))
    path[0]=d.qpos[22:]
    outputs={}
    orig=mujoco.mj_step
    now=0
    for i,a,b in windows:
        start,stop=a*200,b*200
        if start>now:
            advance(m,d,fr,controls[now//4:start//4],path[now+1:start+1])
        assert abs(d.time-a)<1.e-5
        pos=np.empty((stop-start+2,25,3))
        rot=np.empty((stop-start+2,25,4))
        counter=[0]
        def step(model,data):
            orig(model,data)
            j=counter[0]
            pos[j],rot[j]=data.xpos,data.xquat
            counter[0]+=1
        with patch.object(mujoco,'mj_step',step):
            advance(m,d,fr,controls[start//4:stop//4],path[start+1:stop+1])
        assert counter[0]==stop-start
        # Query kinematics on a copy, not the live solver state.
        from copy import copy
        end=copy(d)
        mujoco.mj_forward(m,end)
        pos[-2:]=end.xpos
        rot[-2:]=end.xquat
        assert np.allclose(pos[:-1,24],path[start:stop+1,:3],atol=1.e-9)
        outputs[f'pos{i}']=pos
        outputs[f'rot{i}']=rot
        now=stop
    assert sha256(path[:cut*4+1].tobytes()).hexdigest()==ref['prefix_sha']
    idx,count,u=metrics(path)
    floor=idx/200 if idx<len(path) else None
    assert floor==(when if when<=limit else None),(seed,n,when,floor)
    assert abs(abs(net(u[:min(12001,idx)]))-float(ref['first60']))<1.e-8
    if limit>=3600 or floor:
        assert abs(abs(net(u[:min(720001,idx)]))-float(ref['turns_at_3600']))<1.e-7
    file=Path(f'poses-{seed}-{n}.npz')
    np.savez_compressed(file,**outputs)
    return dict(seed=seed,poses=n,cut_s=cut/50,first_floor=floor,
                segments=windows,motion_sha=sha256(file.read_bytes()).hexdigest(),
                simulated_to=limit,net_to_end=abs(count),source=file.name)
def main():
    by={}
    for stem in ['hour78','sixhour']:
        path=P/(stem+'.csv')
        if not path.exists():path=path.with_suffix('.partial')
        with path.open() as f:
            for r in csv.DictReader(f):by[int(r['seed']),int(r['poses'])]=r
    jobs=[(seed,n,by[seed,n]) for seed in (A,B) for n in (8,7,6)]
    with ProcessPoolExecutor(3) as pool:log=list(pool.map(record,jobs))
    (P/'pose_clips.json').write_text(json.dumps(log,indent=2)+'\n')
    print([(r['seed'],r['poses'],r['first_floor']) for r in log])
if __name__=='__main__':main()
