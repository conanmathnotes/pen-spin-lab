"""Measure S005–015, S045, S058 and S122–123 without meshes or video.

Run in the repository root. Only --simulate imports NumPy/MuJoCo or runs the
upstream evaluator. The default invocation checks the frozen scalar readings.
"""
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
REFERENCE = EVIDENCE / "example_readings.json"
PINS = json.loads((EVIDENCE / "summary.json").read_text("utf-8"))["sha256"]


def check_file(path, key):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[key]:
        raise ValueError(f"Unexpected {path}. Check the pinned commit, LF and Git LFS.")
    return data


def check_player(path):
    """Inspect the external source as data. Do not print the table or execute it."""
    data = check_file(path, "365b.py")
    assert len(data) == 365 and data.count(b"\n") == 1 and data.endswith(b"\n")
    table, = [v.value for v in ast.walk(ast.parse(data.decode("utf-8")))
              if isinstance(v, ast.Constant) and isinstance(v.value, str)
              and len(v.value) == 176]
    assert len(table.encode("utf-8")) == 211
    assert table[6::8][3] == "7"
    print("PASS: 365 bytes incl. LF, 176 characters / 211 UTF-8 bytes, pose 7 joint 4.")


def check_inputs(folder):
    for key in PINS:
        check_file(folder / key, key)
    check_player(folder / "365b.py")
    print("PASS: pinned evaluator, both players and binary scene.")


def turn(q, start, end):
    """Clockwise azimuth change in degrees, unwrapped at 5 ms, not evaluator score."""
    def angle(row):
        w, x, y, z = map(float, row[25:29])
        return math.atan2(2*(x*y + w*z), 1 - 2*(y*y + z*z))
    yaw = [angle(row) for row in q[start:end+1]]
    return -math.degrees(math.fsum(math.remainder(b-a, math.tau)
                                   for a, b in zip(yaw, yaw[1:])))


def measure(main, ctrl, nudge, next_tick):
    """Return a few derived scalars only. qpos arrays include the release frame."""
    for q in (main, ctrl, nudge, next_tick):
        assert len(q) == 12001 and len(q[0]) == 29
    assert all(tuple(x) == tuple(y) for x, y in zip(ctrl[:2001], nudge[:2001]))
    # The extra speed belongs to the pen at step 2000. Positions first change later.
    assert tuple(ctrl[2001]) != tuple(nudge[2001])
    grabs = (8000, 8192, 8384)
    return {
        "physics_hz": 200,
        "opening": {
            "seed": 845230, "tick": 36, "times_ms": [20, 80, 120],
            "index_flexion_deg": [abs(math.degrees(main[i][3])) for i in (4, 16, 24)],
            "one_cycle_s": [40.0, 40.96],
            "clockwise_deg": turn(main, 8000, 8192),
        },
        "nudge": {
            "seed": 845233, "time_s": 10, "delta_vx_mps": 0.1,
            "compare_s": 11.06,
            "thumb_difference_deg": abs(math.degrees(ctrl[2212][20] - nudge[2212][20])),
        },
        "photos": {
            "seed": 845239, "tick": 37, "times_s": [i/200 for i in grabs],
            "clockwise_deg_per_cycle": [turn(next_tick, i, i+192) for i in grabs[:2]],
            "clockwise_deg_total": turn(next_tick, grabs[0], grabs[-1]),
            "center_displacement_mm": [
                1000 * math.dist(next_tick[grabs[0]][22:25], next_tick[i][22:25])
                for i in grabs[1:]],
        },
    }


def replay(folder):
    """Run four independent one-minute trials in memory. No saved trajectories."""
    check_inputs(folder)
    import mujoco
    import numpy as np
    import paired
    import phase48

    paired.verify(folder)
    _, loops, _ = phase48.library(folder)
    assert len(loops) == 48
    table = loops[36]
    first_ten = [tuple(table[(6*j) % 48]) for j in range(10)]
    assert len(set(first_ten)) == 8 and first_ten[8:] == first_ten[:2]
    assert abs(math.degrees(table[0][3]) + 36.89848200642502) < 1e-8

    with (EVIDENCE / "phase48.csv").open(newline="") as f:
        archive = {(int(r["seed"]), int(r["phase"])): r for r in csv.DictReader(f)}
    with (EVIDENCE / "kick.csv").open(newline="") as f:
        kicks = {(int(r["seed"]), float(r["speed_mps"])): r for r in csv.DictReader(f)}

    def run(seed, tick, dv=0.0):
        ev = paired.evaluator(folder)
        m, d, fr = paired.scene(folder)
        assert m.opt.timestep == .005
        q = np.empty((12001, 29))
        raw_step = mujoco.mj_step
        step = 0

        def observe(model, data):
            nonlocal step
            if step == 2000 and dv:
                assert abs(data.time - 10.0) < 1e-8
                data.qvel[22] += dv
            q[step] = data.qpos
            raw_step(model, data)
            step += 1

        ref = kicks[seed, dv] if seed == 845233 else archive[seed, tick]
        with patch.object(mujoco, "mj_step", observe):
            if tick == 37:  # deliberate one-tick change for the final three snapshots
                with patch.object(ev, "run_path", return_value={"play": lambda eye: ([], loops[tick])}):
                    ok, score = ev.evaluate(m, d, fr, folder / "365b.py", seed, None)
            else:
                ok, score = ev.evaluate(m, d, fr, folder / "365b.py", seed, None)
        q[step] = d.qpos
        assert step == 12000 and not d.warning.number.any()
        print(f"Replay #{seed} tick={tick} dv={dv:+g} turns={score:.9f} (ref {ref['turns']})")
        assert ok and math.isclose(float(ref["turns"]), score, rel_tol=0, abs_tol=1e-7)
        return q

    return measure(run(845230, 36), run(845233, None), run(845233, None, .1), run(845239, 37))


def check_readings(data):
    a, b, c = (data[k] for k in ("opening", "nudge", "photos"))
    assert data["physics_hz"] == 200
    assert (a["seed"], a["tick"], a["times_ms"]) == (845230, 36, [20, 80, 120])
    assert [round(x, 2) for x in a["index_flexion_deg"]] == [8.98, 28.06, 33.26]
    assert a["one_cycle_s"] == [40, 40.96] and round(a["clockwise_deg"], 3) == 178.195
    assert (b["seed"], b["time_s"], b["delta_vx_mps"], b["compare_s"]) == (845233, 10, .1, 11.06)
    assert round(b["thumb_difference_deg"], 3) == 1.724
    assert (c["seed"], c["tick"], c["times_s"]) == (845239, 37, [40, 40.96, 41.92])
    assert round(sum(c["clockwise_deg_per_cycle"]), 3) == round(c["clockwise_deg_total"], 3) == 359.24
    assert [round(x, 3) for x in c["center_displacement_mm"]] == [8.506, 19.386]


def main():
    if not __debug__:
        raise SystemExit("Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--player", type=Path, help="Check only the upstream LF source, without importing it")
    mode.add_argument("--check-inputs", type=Path, metavar="DIR", help="Verify the four upstream files only")
    mode.add_argument("--simulate", type=Path, metavar="DIR", help="Run four CPU trials with pinned upstream inputs")
    args = parser.parse_args()
    if args.player:
        return check_player(args.player)
    if args.check_inputs:
        return check_inputs(args.check_inputs)
    data = replay(args.simulate) if args.simulate else json.loads(REFERENCE.read_text("utf-8"))
    print("New simulations" if args.simulate else "Frozen measurements only")
    print(json.dumps(data, indent=2, allow_nan=False))
    check_readings(data)
    if args.simulate:
        reference = json.loads(REFERENCE.read_text("utf-8"))
        for group in ("opening", "nudge", "photos"):
            for key, target in reference[group].items():
                actual = data[group][key]
                pairs = zip(actual, target, strict=True) if isinstance(target, list) else [(actual, target)]
                assert all(math.isclose(a, b, rel_tol=0, abs_tol=1e-7) for a, b in pairs), (group, key)
        print("PASS: four replayed trials agree with frozen scalar readings.")


if __name__ == "__main__":
    main()
