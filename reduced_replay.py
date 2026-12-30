"""Render windows from an uninterrupted replay of one frozen experiment.
Recheck the original score and compute every fixed 10-second bin.
"""
import argparse,csv,json,hashlib
from copy import copy
from unittest.mock import patch
from pathlib import Path
import numpy as np
import mujoco
import sixscreen as sc
from five_family import OUT,sha,cycle,unpack
from phase48 import net
from reduced_player import table

def record(name,seed,expected=None,group='new'):
    p=table(name)
    ref=json.loads((OUT/(name+'_choice.json')).read_text())
    angles,idx=unpack(ref['spec'])
    assert np.array_equal(angles[idx],p)
    if not expected:
        path=OUT/(name+'_'+group+'.csv')
        if not path.is_file() and seed is not None:path=path.with_suffix('.part')
        with path.open() as f:
            selected=[r for r in csv.DictReader(f) if int(r['ready'])]
        if seed is None:
            seed=int(max(selected,key=lambda r:(int(r['active']),float(r['time_s']),-int(r['seed'])))['seed'])
        row=next(x for x in selected if int(x['seed'])==seed)
        expected=[float(row['time_s']),float(row['net']),int(row['active'])]
    length,turn,active=expected
    assert length>12
    m,start,fr,k,cut,pre=sc.prefix(seed)
    # Capture from just before the switch and just before the endpoint.
    # Recompute the prefix with original controls to include the approach.
    play,loops,keys,_,ev=sc.assets()
    m.dof_frictionloss[:22]=fr[0]
    d=mujoco.MjData(m)
    ev.drop(m,d,seed)
    at=cut*4
    stop=at+round(length*200)
    final=stop+(0 if active else 160)
    final=((final+3)//4)*4
    spans=[(at-200,at+800),(final-1400,final)]
    cmds=np.vstack((loops[k][np.arange(cut)%48],p[np.arange(final//4-cut)%48]))
    path=np.empty((final+1,7));path[0]=d.qpos[22:]
    data={}
    step=mujoco.mj_step
    now=0
    for i,(a,b) in enumerate(spans):
        if a>now:sc.advance(m,d,fr,cmds[now//4:a//4],path[now+1:a+1])
        pos=np.empty((b-a+2,25,3));rot=np.empty((b-a+2,25,4))
        count=[0]
        def observe(m,d):
            step(m,d)
            ix=count[0];pos[ix]=d.xpos;rot[ix]=d.xquat;count[0]+=1
        with patch.object(mujoco,'mj_step',observe):
            sc.advance(m,d,fr,cmds[a//4:b//4],path[a+1:b+1])
        cp=copy(d);mujoco.mj_forward(m,cp)
        pos[-2:]=cp.xpos;rot[-2:]=cp.xquat
        assert np.allclose(pos[:-1,24],path[a:b+1,:3],rtol=0,atol=1e-10)
        data['pos'+str(i)]=pos;data['rot'+str(i)]=rot
        now=b
    assert sha(path[:at+1])==sha(pre)
    end,n,u=sc.metrics(path)
    assert end==(len(path) if active else stop)
    w=u[at:end]
    bins=[net(w[j:j+2001]) for j in range(0,len(w)-2000,2000)]
    score=abs(net(w))
    assert abs(score-turn)<1e-7
    if active:assert len(bins)==360 and min(map(abs,bins))>=1
    s=np.imag((w[:-1,0]-1j*w[:-1,1])*(w[1:,0]+1j*w[1:,1]))/(2*np.pi)
    full=abs(np.r_[0.,np.cumsum(s)])
    for i,(a,b) in enumerate(spans):data['score'+str(i)]=full[np.arange(a-at,b-at+1).clip(0,len(full)-1)]
    stem=name+('_extra' if group=='extra' else '')+'_film'
    f=Path(stem+'.npz')
    np.savez_compressed(f,**data)
    info=dict(name=name,seed=seed,cut_s=cut/50,targets=len(angles),layout=idx.tolist(),
        loop_sha=sha(p),prefix=sha(pre),trajectory_sha=sha(path),active=active,
        seconds=length,post_turns=score,min10=min(map(abs,bins)),bins=bins,
        tail_start=(final-1400-at)/200,motion_sha=hashlib.sha256(f.read_bytes()).hexdigest())
    (OUT/(stem+'.json')).write_text(json.dumps(info,indent=2)+'\n')
    print({k:v for k,v in info.items() if k not in ('layout','bins')})
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--seed',type=int)
    ap.add_argument('--group',choices=['new','reserve','matched','extra'],default='new')
    ap.add_argument('--search',action='store_true')
    a=ap.parse_args()
    witness=None
    if a.search:
        path=OUT/(a.name+'_h.jsonl')
        choice=json.loads((OUT/(a.name+'_choice.json')).read_text())
        r=next(r for r in map(json.loads,path.read_text().splitlines()) if r[0]==choice['winner'])
        ix=max(range(len(r[-1])),key=lambda j:(r[-1][j][0],r[-1][j][1]))
        shot=r[4][ix];a.seed=r[2][ix];witness=[shot[1],shot[2],shot[0]]
    record(a.name,a.seed,witness,a.group)
