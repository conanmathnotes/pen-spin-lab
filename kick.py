"""Matched world-X impulses at t=10 s, with unmodified CPU scoring."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import argparse
import csv
import json

import mujoco
import numpy as np

from paired import FIRST, COUNT, evaluator, scene, verify

SPEEDS = (0., .10, .50)
CYCLES = (0, 1, 5, 10, 20, 50)
STEP_HZ = 200
KICK = 10 * STEP_HZ
SAMPLES = KICK + 20 + np.array(CYCLES) * 192


def run(ev, root, m, d, friction, seed, dv):
    step = mujoco.mj_step
    n = 0
    trace = np.empty((12001, 7))

    def hooked(model, data):
        nonlocal n
        if n == 0:
            trace[0] = data.qpos[22:]
        if n == KICK:
            assert abs(data.time - 10.) < 1e-8
            if dv:
                data.qvel[22] += dv
        step(model, data)
        n += 1
        trace[n] = data.qpos[22:]

    with patch.object(mujoco, "mj_step", hooked):
        ok, turns = ev.evaluate(m, d, friction, root/"365b.py", seed, None)
    if n != 12000 or d.warning.number.any() or not np.isfinite(trace).all():
        raise RuntimeError(f"Inspect solver failure at {seed}, dv={dv}, step={n}")
    axis = ev.axis(trace[:, 3:])
    xy = axis[10000:, 0] + 1j * axis[10000:, 1]
    tail = abs((xy[:-1].conj()*xy[1:]).imag.sum()) / (2*np.pi)
    return ok, turns, float(tail) if ok else "", trace, axis


def measure(job):
    root, start = job
    ev = evaluator(root)
    m, d, friction = scene(root)
    assert m.jnt_type[-1] == mujoco.mjtJoint.mjJNT_FREE and m.jnt_dofadr[-1] == 22
    assert np.isclose(m.body_mass[-1], .035) and np.isclose(m.opt.timestep, .005)
    assert np.allclose(m.body_ipos[-1], 0)
    rows = []
    for seed in range(start, start+4):
        for dv in SPEEDS:
            ok, turns, tail, trace, axis = run(ev, root, m, d, friction, seed, dv)
            if not dv:
                ref, u, base_ok = trace, axis, ok
            assert np.array_equal(ref[:KICK+1], trace[:KICK+1])
            row = dict(seed=seed, speed_mps=dv, passed=int(ok), baseline_pass=int(base_ok),
                       turns=turns, last_10s_turns=tail)
            for c, i in zip(CYCLES, SAMPLES):
                valid = ok and base_ok
                row[f"mm_{c}"] = 1000*np.linalg.norm(trace[i,:3]-ref[i,:3]) if valid else ""
                row[f"deg_{c}"] = np.degrees(np.arccos(np.clip(abs(axis[i]@u[i]),0,1))) if valid else ""
            rows.append(row)
    return rows


def summarize(rows, out):
    with (out/"paired.csv").open() as f:
        base = {int(r["seed"]):r for r in csv.DictReader(f) if r["mode"]=="baseline"}
    assert len(base)==COUNT and len(rows)==len(SPEEDS)*COUNT
    result = {}
    for dv in SPEEDS:
        all_rows = [r for r in rows if r["speed_mps"]==dv]
        assert {r["seed"] for r in all_rows} == set(base)
        for r in all_rows:
            orig = base[r["seed"]]
            assert int(orig["passed"]) == r["baseline_pass"]
            if not dv:
                assert float(orig["turns"]) == r["turns"]
        eligible = [r for r in all_rows if r["baseline_pass"]]
        both = [r for r in eligible if r["passed"]]
        stats = dict(baseline_pass=len(eligible), both_pass=len(both),
                     gained=sum(r["passed"] for r in all_rows if not r["baseline_pass"]),
                     tail_turns_min_median_max=[float(v) for v in np.percentile(
                         [r["last_10s_turns"] for r in both], [0,50,100])] if both else None)
        if dv and both:
            for c, step in zip(CYCLES, SAMPLES):
                mm = np.array([r[f"mm_{c}"] for r in both])
                deg = np.array([r[f"deg_{c}"] for r in both])
                stats[f"t={step / STEP_HZ:.2f}"] = dict(median_mm=float(np.median(mm)),
                                median_deg=float(np.median(deg)), close=int(((mm<=8)&(deg<=5)).sum()))
        result[dv] = stats
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream",type=Path,default=Path("unitree"))
    p.add_argument("--out",type=Path,default=Path("results"))
    p.add_argument("--workers",type=int,default=12)
    args = p.parse_args()
    verify(args.upstream)
    jobs = [(args.upstream, i) for i in range(FIRST, FIRST+COUNT, 4)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for batch in pool.map(measure, jobs) for r in batch]
    with (args.out/"kick.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    results = summarize(rows, args.out)
    meta = dict(script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                workers=args.workers, zero_impulse_checks=COUNT, results=results)
    (args.out/"kick.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
