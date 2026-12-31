"""Verify release-time reversal. Standard library by default.

With --replay, use the pinned upstream evaluator and the literal reverse of
the full 48-row table. Stop after the 20 ms tick containing the recorded
first floor contact. A wrong contact time (even one sample) fails the audit.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from statistics import median
from unittest.mock import patch
import argparse
import csv
import json
import math


def read(root, stem):
    with (root/(stem+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


@lru_cache(None)
def scene():
    import paired
    import numpy as np
    root = Path('unitree')
    paired.verify(root)
    m,d,fr = paired.scene(root)
    ev = paired.evaluator(root)
    play = run_path(str(root/'365b.py'))['play']
    # The synthetic input starts at tick 18. Undo that shift, then read
    # the entire table in reverse, independently of reverse_drop.schedules.
    backwards = np.roll(np.asarray(play([0.,0.,0.,1.,0.,0.])[1]),18,axis=0)[::-1]
    return m,d,fr,ev,backwards


def replay(row):
    import numpy as np
    m,d,fr,ev,backwards = scene()
    seed,k = int(row['seed']),int(row['phase'])
    offset = (7-k//6)*6 + k%6
    commands = np.roll(backwards,-offset,axis=0)
    ev.TICKS = math.ceil(round(200*float(row['floor_s']))/4)
    original = ev.axis
    checks = []
    def axis(q):
        u = original(q)
        if q.ndim == 2:
            path = q.base
            (pen,) = np.flatnonzero(m.geom_bodyid == m.nbody-1)
            r,h = m.geom_size[pen,:2]
            bottom = path[:,2]-r*np.sqrt(np.maximum(0,1-u[:,2]**2))-h*abs(u[:,2])
            end = np.flatnonzero(bottom<=0)[0]
            assert end/200 == float(row['floor_s'])
            z = u[:end,0]+1j*u[:end,1]
            acc = np.r_[0., np.cumsum((z[:-1].conj()*z[1:]).imag)/(2*np.pi)]
            assert abs(acc[-1]-float(row['signed_turns'])) < 1e-9
            assert abs(acc.max()-float(row['peak_from_drop'])) < 1e-9
            # Largest positive net change between ANY two sampled times.
            gain = acc-np.minimum.accumulate(acc)
            j = int(gain.argmax())
            i = int(acc[:j+1].argmin())
            checks.append((float(gain[j]), seed, k, i/200, j/200))
        return u
    with patch.object(ev,'axis',axis), patch.object(ev,'run_path',return_value={'play':lambda obs:([],commands)}):
        ok,turns = ev.evaluate(m,d,fr,Path('unitree/365b.py'),seed,None)
    assert not ok and not d.warning.number.any() and len(checks)==1
    assert abs(turns-abs(float(row['signed_turns']))) < 1e-9
    return checks[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path,nargs='?',default=Path('evidence'))
    p.add_argument('--forward',type=Path,help='directory with phase48.csv (defaults to root)')
    p.add_argument('--replay',action='store_true')
    p.add_argument('--workers',type=int,default=8)
    a = p.parse_args()
    base = Path(__file__).resolve().parent
    fwd = read(a.forward or a.root,'phase48')
    rev = read(a.root,'reverse_drop')
    info = json.loads((a.root/'reverse_drop.json').read_text())
    assert info['data']==sha(a.root/'reverse_drop.csv')
    assert info['script']==sha(base/'reverse_drop.py')
    assert all(sha(base/k)==v for k,v in info['helpers'].items())
    grid = [(s,k) for s in range(845230,845358) for k in range(48)]
    for data in (rev,fwd):
        assert [(int(r['seed']),int(r['phase'])) for r in data]==grid
    for r,b in zip(rev,fwd):
        k = int(r['phase'])
        assert r['chosen']==b['chosen'] and int(r['opening_pose'])==k//6+1
        assert int(r['opening_ms'])==120-20*(k%6)
        assert 0<float(r['floor_s'])<=60 and r['passed']==r['reverse_pass']=='0'
        assert 0<=float(r['peak_s'])<float(r['floor_s'])
        assert float(r['peak_from_drop'])+1e-9>=max(float(r['signed_turns']),0.)
    assert sum(int(r['upstream_check']) for r in rev)==info['upstream_checks']==32
    for name,data in [('forward',fwd),('backward',rev)]:
        chosen=[r for r in data if r['phase']==r['chosen']]
        won=[r for r in data if r['passed']=='1']
        assert len(chosen)==128
        print(name,'selected',sum(int(r['passed']) for r in chosen),'any',len(set(r['seed'] for r in won)),'cells',len(won))
    times=[float(r['floor_s']) for r in rev]
    print('first floor (<1 s, median, latest)',sum(t<1 for t in times),median(times),max(times))
    for key in ('floor_s','peak_from_drop'):
        print(key,max(rev,key=lambda r:float(r[key])))
    if a.replay:
        with ProcessPoolExecutor(a.workers) as pool:
            result=list(pool.map(replay,rev,chunksize=8))
        print('Verified first hit and signed scores:',len(result))
        print('Greatest positive interval (effective turns,seed,phase,start,end):',max(result))
        print('Longest-lived trial, best interval:',result[times.index(max(times))])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    main()
