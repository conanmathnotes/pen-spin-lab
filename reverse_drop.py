"""Reverse all eight targets starting at release. No pre-spin or replayed state.

phase is numbered exactly as in phase48.csv. Keep both the opening target
and its remaining ticks, then move BACK one pose at each boundary. This is
a bijection onto all 48 rotations of the reversed 48-command cycle.
Run in the lab root with a verified unitree/ folder (see README).
"""
import argparse
import csv
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import paired
import sixscreen as sc
from phase48 import digest, net

SEEDS = range(845230, 845358)
HZ = 200
TICKS = 3000
NAME = "reverse_drop"


def schedules(loops):
    original = loops[0]
    poses = original[::6]
    reversed_loops = []
    for k in range(48):
        pose, elapsed = divmod(k, 6)
        targets = poses[(pose - (elapsed + np.arange(48)) // 6) % 8]
        assert np.array_equal(targets[:6-elapsed], loops[k][:6-elapsed])
        assert np.array_equal(targets[6-elapsed], poses[(pose-1) % 8])
        reversed_loops.append(targets)
    assert {digest(a) for a in reversed_loops} == {digest(a[::-1]) for a in loops}
    assert len({digest(a) for a in reversed_loops}) == 48
    assert np.array_equal(reversed_loops[42], original[::-1])
    return reversed_loops


def measure(trace, axis, radius, half):
    """Use the actual compiled cylinder dimensions, including float rounding."""
    u = axis(trace[:, 3:])
    z = u[:, 2]
    bottom = trace[:, 2] - radius*np.sqrt(np.maximum(0., 1.-z*z)) - half*abs(z)
    hits = np.flatnonzero(bottom <= 0)
    end = int(hits[0]) if hits.size else len(trace)
    return end, net(u[:end]), u


def trial(job):
    seed, start, stop = job
    play, loops, keys, _, ev = sc.assets()
    m, d, fr = paired.scene(sc.ROOT)
    (pen,) = np.flatnonzero(m.geom_bodyid == m.nbody-1)
    radius, half = m.geom_size[pen,:2]
    assert np.allclose([radius,half], [.008,.115], atol=1e-8, rtol=0)
    reach = np.hypot(radius,half) + 1e-9
    assert m.opt.timestep == .005 and ev.TICKS == TICKS and ev.CONTROL_HZ == 50
    back = schedules(loops)
    m.dof_frictionloss[:22] = fr[0]
    eye = ev.drop(m, d, seed)
    assert not np.any(d.qvel)
    q0 = d.qpos.copy()
    chosen = keys[digest(play(eye)[1])]
    path = np.empty((12001, 7))
    rows = []
    for k in range(start, stop):
        m.dof_frictionloss[:22] = fr[0]
        assert np.array_equal(ev.drop(m, d, seed), eye)
        assert np.array_equal(q0, d.qpos) and not np.any(d.qvel)
        path[0] = d.qpos[22:]
        loop = back[k]
        # Only stop after a floor hit, which permanently disqualifies a trial.
        # Keep 5 ms samples even though we check for hits in 0.50 s chunks.
        for tick in range(0, TICKS, 25):
            seg = path[4*tick+1:4*tick+101]
            sc.advance(m, d, fr, loop[(tick+np.arange(25)) % 48], seg)
            if seg[:,2].min() < reach and measure(seg,ev.axis,radius,half)[0] < 100:
                break
        trace = path[:4*tick+101]
        assert np.isfinite(trace).all()
        end, signed, axes = measure(trace,ev.axis,radius,half)
        hit = end < len(trace)
        assert hit or end == 12001
        # + means counterclockwise from above, opposite to the original.
        u = axes[:end,0] + 1j*axes[:end,1]
        total = np.cumsum((u[:-1].conj()*u[1:]).imag)/(2*np.pi)
        assert abs(signed-total[-1]) < 1e-9
        peak = int(np.argmax(total))
        win = [net(axes[j:j+2001]) for j in range(0,end-2000,2000)]
        passed = False
        # All survivors and a preselected subset of failures are independently
        # replayed for 60 s by the original evaluator, including its touch test.
        checked = not hit or (k == chosen and (seed-SEEDS.start) % 4 == 0)
        if checked:
            def policy(obs):
                assert np.array_equal(obs, eye)
                return [], loop
            with patch.object(ev, 'run_path', return_value={'play':policy}):
                passed, turns = ev.evaluate(m,d,fr,sc.ROOT/'365b.py',seed,None)
            assert not d.warning.number.any()
            assert abs(turns-abs(signed)) < 1e-9 and not (hit and passed)
        rows.append(dict(seed=seed, phase=k, chosen=chosen, opening_pose=k//6+1,
                         opening_ms=20*(6-k%6), floor_s=end/HZ if hit else '',
                         signed_turns=signed, peak_from_drop=max(0.,float(total[peak])),
                         peak_s=(peak+1)/HZ if total[peak]>0 else 0.,
                         first10=win[0] if win else '', last10=win[-1] if not hit else '',
                         min10=min(win) if not hit else '', passed=int(passed),
                         reverse_pass=int(passed and signed>=10),
                         upstream_check=int(checked)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, default=Path('results'))
    a = parser.parse_args()
    paired.verify(sc.ROOT)
    a.out.mkdir(parents=True,exist_ok=True)
    target = a.out/(NAME+'.csv')
    partial = target.with_suffix('.partial')
    if target.exists() or target.with_suffix('.json').exists():
        raise FileExistsError('Choose a new --out for another run.')
    elapsed = time.monotonic()
    jobs = [(s,i,i+8) for s in SEEDS for i in range(0,48,8)]
    rows = []
    with partial.open('x', newline='') as f, ProcessPoolExecutor(a.workers) as pool:
        for batch in pool.map(trial, jobs):
            if not rows:
                w = csv.DictWriter(f, fieldnames=list(batch[0]))
                w.writeheader()
            w.writerows(batch)
            rows.extend(batch)
            f.flush()
            if len(rows) % 768 == 0:
                print(len(rows), 'no floor',sum(r['floor_s']=='' for r in rows),
                      'opposite',sum(r['reverse_pass'] for r in rows),flush=True)
    assert [(r['seed'],r['phase']) for r in rows] == [(s,k) for s in SEEDS for k in range(48)]
    partial.rename(target)
    def hashfile(p):
        return sha256(Path(p).read_bytes()).hexdigest()
    info = dict(trials=len(rows), seeds=len(SEEDS), workers=a.workers, elapsed_s=time.monotonic()-elapsed,
                python=platform.python_version(), mujoco=mujoco.__version__, numpy=np.__version__,
                data=hashfile(target), script=hashfile(__file__), pins=paired.PIN,
                helpers={p:hashfile(Path(__file__).parent/p) for p in ('phase48.py','sixscreen.py','paired.py')},
                no_floor=sum(r['floor_s']=='' for r in rows), passed=sum(r['passed'] for r in rows),
                reverse_pass=sum(r['reverse_pass'] for r in rows),
                upstream_checks=sum(r['upstream_check'] for r in rows))
    target.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)


if __name__ == '__main__':
    main()
