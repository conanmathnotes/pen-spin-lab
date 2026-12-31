"""One-minute, paired pen-width test. Run next to paired.py with the pinned upstream files."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
from runpy import run_path
from unittest.mock import patch

import mujoco
import numpy as np
import paired

BATCHES = {"A": paired.FIRST, "B": 912400}
WIDTH = (14.4, 16.0, 17.6)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def resized(root, mm):
    """Extrapolate the two supplied cylinders. Keep the compiled hand unchanged."""
    m, d, friction = paired.scene(root)
    thick = paired.scene(root, True)[0]
    body = m.nbody - 1
    pen, = np.flatnonzero(m.geom_bodyid == body)
    node = m.body_bvhadr[body]
    assert m.body_bvhnum[body] == 1 and m.body_dofnum[body] == 6
    assert m.geom_type[pen] == mujoco.mjtGeom.mjGEOM_CYLINDER
    assert m.body_mass[body] == thick.body_mass[body]
    assert m.geom_size[pen, 1] == thick.geom_size[pen, 1]
    a, b = m.geom_size[pen, 0], thick.geom_size[pen, 0]
    np.testing.assert_allclose([a, b], [0.008, 0.0088])
    r = mm / 2000
    # Box half-extents vary linearly with radius. For a fixed mass and
    # length, each principal moment is affine in r^2. Use the two supplied
    # inertias to keep their mesh/rounding corrections in this model family.
    for arr, i, scale in (("geom_aabb", pen, (r-a)/(b-a)),
                          ("bvh_aabb", node, (r-a)/(b-a)),
                          ("body_inertia", body, (r*r-a*a)/(b*b-a*a))):
        x = getattr(m, arr)[i]
        x += scale * (getattr(thick, arr)[i] - x)
    m.geom_size[pen, 0] = r
    m.geom_rbound[pen] = np.linalg.norm(m.geom_size[pen])
    # mj_setConst also rounds unrelated precompiled hand constants differently.
    # Rebuild on a copy, transfer only the pen's rotational entries.
    tmp = copy.copy(m)
    mujoco.mj_setConst(tmp, mujoco.MjData(tmp))
    rot = slice(m.body_dofadr[body] + 3, m.body_dofadr[body] + 6)
    for arr in ("dof_invweight0", "dof_M0", "dof_length"):
        getattr(m, arr)[rot] = getattr(tmp, arr)[rot]
    m.body_invweight0[body, 1] = tmp.body_invweight0[body, 1]
    mujoco.mj_resetData(m, d)
    return m, d, friction


def validate(root):
    rebuilt = resized(root, 17.6)[0]
    reference = paired.scene(root, True)[0]
    for key in ("geom_size", "geom_rbound", "geom_aabb", "bvh_aabb",
                "body_inertia", "body_invweight0", "dof_M0", "dof_invweight0",
                "dof_length"):
        np.testing.assert_allclose(getattr(rebuilt, key), getattr(reference, key),
                                   atol=2e-9, rtol=1e-6, err_msg=key)
    thin = resized(root, 14.4)[0]
    return dict(mass_kg=float(thin.body_mass[-1]), length_m=2*thin.geom_size[-1, 1],
                thin_inertia=thin.body_inertia[-1].tolist(), checked_mm=17.6,
                geometry_atol=2e-9, rtol=1e-6)


def run(job):
    root, batch, start = job
    ev = paired.evaluator(root)
    player = root / "365b.py"
    play = run_path(str(player))["play"]
    scenes = [resized(root, 14.4), paired.scene(root), paired.scene(root, True)]
    rows = []
    for seed in range(start, start+4):
        for mm, (m, d, friction) in zip(WIDTH, scenes):
            m.dof_frictionloss[:22] = friction[0]
            eye = ev.drop(m, d, seed)
            intro, loop = play(eye)
            assert not intro and len(loop) == 48
            h = sha256(np.asarray(loop, dtype="<f8").tobytes()).hexdigest()
            state = (d.qpos.tobytes(), d.qvel.tobytes(), tuple(eye), h)
            if mm == WIDTH[0]:
                first = state
            assert state == first, (batch, seed, mm)
            # Read the evaluator's final trajectory without changing its scoring.
            axis = ev.axis
            hits = []

            def observe(q):
                direction = axis(q)
                if q.ndim == 2:
                    trace = q.base
                    assert trace.shape == (len(q), 7) and np.shares_memory(trace, q)
                    pen, = np.flatnonzero(m.geom_bodyid == m.nbody-1)
                    r, half = m.geom_size[pen, :2]
                    z = direction[:, 2]
                    bottom = trace[:, 2] - r*np.sqrt(np.maximum(0, 1-z*z)) - half*abs(z)
                    contact = np.flatnonzero(bottom <= 0)
                    hits.append(float(contact[0]*m.opt.timestep) if len(contact) else "")
                return direction

            with patch.object(ev, "axis", observe):
                passed, turns = ev.evaluate(m, d, friction, player, seed, None)
            assert not d.warning.number.any() and len(hits) == 1
            assert not passed or hits[0] == ""
            rows.append(dict(batch=batch, seed=seed, diameter_mm=mm, passed=int(passed),
                             turns=float(turns), first_floor_s=hits[0], loop_sha256=h))
    return rows


def summarize(rows, group):
    sample = [r for r in rows if group == "both" or r["batch"] == group]
    passes = {w: {r["seed"] for r in sample if r["diameter_mm"] == w and r["passed"]}
              for w in WIDTH}
    base = passes[16]
    trials = len(sample)//3
    pattern = Counter("".join(str(int(s in passes[w])) for w in WIDTH)
                      for s in {r["seed"] for r in sample})
    assert sum(pattern.values()) == trials
    return dict(trials_per_width=trials, pass_patterns=dict(sorted(pattern.items())),
                by_mm={w: dict(passed=len(v), gained_vs_16=len(v-base),
                               lost_vs_16=len(base-v)) for w, v in passes.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, default=Path("unitree"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    paired.verify(args.upstream)
    model = validate(args.upstream)
    jobs = [(args.upstream, b, i) for b, start in BATCHES.items()
            for i in range(start, start+paired.COUNT, 4)]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for block in pool.map(run, jobs):
            rows.extend(block)
            if len(rows) % 96 == 0:
                print("Trials:", len(rows), flush=True)
    summary = {g: summarize(rows, g) for g in (*BATCHES, "both")}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out/"diameter.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(pins=paired.PIN, script_sha256=digest(Path(__file__)),
                paired_sha256=digest(Path(paired.__file__)), csv_sha256=digest(path),
                mujoco=mujoco.__version__, numpy=np.__version__, python=platform.python_version(),
                platform=platform.platform(), workers=args.workers, first=BATCHES,
                count_each=paired.COUNT, pattern_order_mm=WIDTH, model=model, summary=summary)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
