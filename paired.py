"""Paired CPU tests against an unchanged, pinned upstream evaluator."""
import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
from runpy import run_path
from unittest.mock import patch

import mujoco
import numpy as np

PIN = {
    "365b.py": "03f54aafa3c4c2de609832a572a0e46242929403bbbad74af00d6ce09f8cab3b",
    "365b-thick.py": "856e02999b8ace66e52a9cb970f21fcc03d5f7cbc7e811b0c8d4696e3ff6c19e",
    "eval.py": "d37e8cccba3bcc17f3421f79508d3903bb35eae0acc5962370e31b851ceaf458",
    "scene.npz": "04d32013c179d2f3272e0d4bb07e473465a25f9193ab30be94ae449903fd22cc",
}
FIRST = 845230
COUNT = 128
MODES = ("baseline", "swapped", "wrong_axis", "wrong_height", "late_pose", "thick", "adjusted")


def verify(root):
    for name, expected in PIN.items():
        if sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Check Git version, LF and Git LFS for {root/name}")


def evaluator(root):
    spec = importlib.util.spec_from_file_location("pen_eval", root / "eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scene(root, thick=False):
    with np.load(root / "scene.npz") as src:
        blob = src["mjb_thick" if thick else "mjb"].tobytes()
        m = mujoco.MjModel.from_binary_path("hand.mjb", {"hand.mjb": blob})
        return m, mujoco.MjData(m), (src["static"], src["dynamic"], src["speed"].item())


def measure(job):
    root, mode, start, stop = job
    ev = evaluator(root)
    m, d, friction = scene(root, mode in ("thick", "adjusted"))
    player = root / ("365b-thick.py" if mode == "adjusted" else "365b.py")
    original = run_path(str(player))["play"]
    rows = []
    for seed in range(start, stop):
        other_seed = FIRST + (seed - FIRST + 37) % COUNT
        # The evaluator resets and re-drops the real pen before calling play.
        m.dof_frictionloss[:22] = friction[0]
        other = ev.drop(m, d, other_seed)
        eye = ev.drop(m, d, seed)
        used = list(eye)
        if mode in ("swapped", "wrong_axis"):
            used[3:] = other[3:]
        if mode in ("swapped", "wrong_height"):
            used[2] = other[2]
        if mode == "swapped":
            used[:2] = other[:2]
        intro, loop = original(used)
        assert not intro and len(loop) == 48
        if mode == "late_pose":
            loop = loop[6:] + loop[:6]
        digest = sha256(np.asarray(loop, dtype="<f8").tobytes()).hexdigest()

        def intervention(observation):
            assert np.array_equal(observation, eye)
            return intro, loop

        if mode in ("baseline", "thick", "adjusted"):
            ok, turns = ev.evaluate(m, d, friction, player, seed, None)
        else:
            # Only change the callback for choosing targets, never physics or scoring.
            with patch.object(ev, "run_path", return_value={"play": intervention}):
                ok, turns = ev.evaluate(m, d, friction, player, seed, None)
        rows.append(dict(seed=seed, mode=mode, passed=int(ok), turns=float(turns),
                         donor=other_seed if mode in ("swapped", "wrong_axis", "wrong_height") else "",
                         observed_height=eye[2], used_height=used[2],
                         observed_yaw_deg=np.degrees(np.arctan2(eye[4], eye[3])),
                         used_yaw_deg=np.degrees(np.arctan2(used[4], used[3])),
                         loop_sha256=digest))
    return rows


def summarize(rows, ref):
    by = {k: {r["seed"]: r for r in rows if r["mode"] == k} for k in MODES}
    seeds = set(range(FIRST, FIRST + COUNT))
    assert len(rows) == COUNT * len(MODES) and all(set(v) == seeds for v in by.values())
    base = by["baseline"]
    for seed, row in by["swapped"].items():
        assert row["loop_sha256"] == base[row["donor"]]["loop_sha256"]
    lines = ref.read_text().splitlines()
    assert len(lines) == COUNT + 1
    for i, line in enumerate(lines[:-1]):
        seed, turns, _, _, label = line.split()
        assert int(seed) == FIRST + i
        item = base[int(seed)]
        assert turns == format(item["turns"], ".2f")
        assert label == ("PASS" if item["passed"] else "FAIL")
    results = {}
    for mode in MODES:
        ctrl = by["thick"] if mode == "adjusted" else base
        pairs = Counter((ctrl[i]["passed"], by[mode][i]["passed"]) for i in seeds)
        results[mode] = dict(passed=pairs[1, 1]+pairs[0, 1], trials=COUNT,
                             vs="thick" if mode == "adjusted" else "baseline",
                             lost=pairs[1, 0], gained=pairs[0, 1], both=pairs[1, 1],
                             neither=pairs[0, 0], delta_pp=100*(pairs[0, 1]-pairs[1, 0])/COUNT)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, default=Path("unitree"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    verify(args.upstream)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(args.upstream, mode, i, i+4) for mode in MODES for i in range(FIRST, FIRST+COUNT, 4)]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool, (args.out/"paired.csv").open("w", newline="") as f:
        for group in pool.map(measure, jobs):
            if not rows:
                writer = csv.DictWriter(f, fieldnames=list(group[0]))
                writer.writeheader()
            writer.writerows(group)
            rows.extend(group)
            f.flush()
            if len(rows) % COUNT == 0:
                print(group[-1]["mode"], len(rows), flush=True)
    results = summarize(rows, args.out/"reference.log")
    meta = dict(source="bbf62bc062c414a93d293769867ca0a9adfae2ae", sha256=PIN,
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                python=platform.python_version(), platform=platform.platform(),
                mujoco=mujoco.__version__, numpy=np.__version__, workers=args.workers,
                first=FIRST, count=COUNT, shift=37, cli_matches=COUNT, results=results)
    (args.out/"summary.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
