"""Portable six-pose policy adapter. Upstream program supplied separately.
The no-feedback phase switch is computed at release. Never inspect the
simulation again in play(). Use EP07_SIX=E for the refinement if present.
"""
from pathlib import Path
from runpy import run_path
from functools import lru_cache
from hashlib import sha256
import json,os
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent if HERE.name=='experiments' else HERE
SOURCE=BASE/'unitree'/'365b.py'
PIN='03f54aafa3c4c2de609832a572a0e46242929403bbbad74af00d6ce09f8cab3b'

def config(variant):
    name={'D':'evo','E':'refine'}[variant]+'_confirm.json'
    for folder in [BASE/'evidence',BASE/'results']:
        path=folder/name
        if path.is_file():return json.loads(path.read_text(encoding='utf-8'))
    raise FileNotFoundError(name)

@lru_cache(None)
def load(variant):
    if sha256(SOURCE.read_bytes()).hexdigest()!=PIN:raise ValueError('Check upstream revision')
    upstream=run_path(str(SOURCE))['play']
    base=np.roll(np.array(upstream([0.,0.,0.,1.,0.,0.])[1],dtype=float),18,axis=0)
    p=base[::6]
    assert len(p)==8 and np.array_equal(np.repeat(p,6,axis=0),base)
    starts={np.roll(base,-i,axis=0).tobytes():i for i in range(48)}
    info=config(variant)
    ratio=np.repeat([1.,.5,0.,.5,1.],[4,5,4,4,5])
    poses=p[[0,1,2,3,4,6]].copy()
    poses[4]=(1-ratio)*p[4]+ratio*p[5]
    for pose,joint,delta in info['centiradian_deltas']:
        poses[pose,joint]+=delta/100
    seq=np.repeat(poses[np.array(info['pose_order_from_switch'])-1],6,axis=0)
    if (len(np.unique(seq,axis=0))!=6 or seq.shape!=(48,22)
        or sha256(seq.astype('<f8').tobytes()).hexdigest()!=info['loop_sha']):
        raise ValueError('Unexpected command table')
    return upstream,starts,seq

def play(eye):
    upstream,starts,seq=load(os.getenv('EP07_SIX','D'))
    intro,raw=upstream(eye)
    assert not len(intro)
    original=np.asarray(raw,dtype=float)
    k=starts[original.tobytes()]
    ticks=500+(42-k-500)%48
    return original[np.arange(ticks)%48].tolist(),seq.tolist()

if __name__=='__main__':
    up,starts,seq=load(os.getenv('EP07_SIX','D'))
    assert len(starts)==48
    first,loop=play([0.,0.,0.,1.,0.,0.])
    print('Verified 48 initial phases and six targets, SHA256',sha256(seq.astype('<f8').tobytes()).hexdigest())
