"""EP07 · Recalculate the nine chapters from frozen tables with Python 3.12.

No simulation runs, network access, private files or external packages needed.
Run with --suite to include the file manifest and the detailed original audits.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

from measure_examples import check_readings, REFERENCE, ROOT, EVIDENCE
from seed_index import verify as verify_seeds

DATA = EVIDENCE


def read(stem):
    with (DATA / f"{stem}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def meta(stem):
    return json.loads((DATA / f"{stem}.json").read_text("utf-8-sig"))


def only(rows, **fields):
    match, = [r for r in rows if all(r[k] == str(v) for k, v in fields.items())]
    return match


def start(yaw_deg, encoded_height, clockwise_deg=0):
    # Unit-length horizontal projection: the angle term is an approximation
    # when the actual projected axis is shorter. Check selected ticks against CSV.
    a = math.radians(yaw_deg - clockwise_deg)
    axis = complex(math.cos(a), math.sin(a))
    return (-15278875 * (axis ** 1e-6).imag - 139.94 * encoded_height + 18.299) % 48


def phase_example():
    grid = read("phase48")
    chosen = {int(r["seed"]): r for r in grid if r["phase"] == r["chosen"]}
    assert len(chosen) == 128
    for r in chosen.values():
        assert int(start(float(r["yaw_deg"]), float(r["encoded_h"]))) == int(r["chosen"])
    r = chosen[845230]
    phase = [start(float(r["yaw_deg"]), float(r["encoded_h"]), d) for d in (0, 7.5, 90)]
    assert [int(x) for x in phase] == [36, 38, 12]
    assert abs(phase[0] - 36.1645) < .0001
    # Directional illustration only, staying away from the modulo boundary.
    assert start(float(r["yaw_deg"]), float(r["encoded_h"])+.001) < phase[0]
    return phase


def opening():
    layers = (163, 512, 256, 128, 22)
    counts = [(i+1)*j for i, j in zip(layers, layers[1:])]
    assert sum(counts) == 251030
    target = math.degrees(((ord("7")+26) % 226 - 127) * .014)
    assert round(target, 2) == -36.90
    # Display indices only. The actual 22-dimensional vectors stay upstream.
    poses = [((36+i) % 48)//6+1 for i in range(60)]
    blocks = [(p, len(list(group))) for p, group in itertools.groupby(poses)]
    assert len(set(poses)) == 8 and blocks[8:] == blocks[:2] and all(n == 6 for _, n in blocks)
    assert 8*22 == 176 and 22*50 == 1100 and 48*20 == 960
    t, shifted, quarter = phase_example()
    a = READINGS["opening"]
    print(f"01  Actor {counts} = {sum(counts)} parameters. 22 × 50 = 1100 targets/s.")
    print(f"    8 × 22 = 176 characters. '7' → {target:.4f}°. Ten blocks {poses[::6]}.")
    print(f"    #845230 {t:.4f} → {int(t)}, clockwise 7.5° → {int(shifted)} "
          f"({20*(6-int(shifted)%6)} ms left), 90° → {int(quarter)}.")
    print(f"    One 960 ms cycle at 40 s → {a['clockwise_deg']:.3f}° clockwise.")


def starts():
    rows = read("phase48")
    assert len(rows) == len({(r["seed"], r["phase"]) for r in rows}) == 6144
    assert {int(r["phase"]) for r in rows} == set(range(48))
    wins = [r for r in rows if int(r["passed"])]
    best = Counter(int(r["phase"]) for r in wins)
    chosen = {int(r["seed"]) for r in wins if r["phase"] == r["chosen"]}
    assert best.most_common(1) == [(13, 61)] and len(wins) == 1928 and len(chosen) == 111
    assert len({r["seed"] for r in wins}) == 128
    bad, good = [only(rows, seed=845239, phase=p) for p in (36, 37)]
    assert bad["chosen"] == "36" and float(bad["floor_s"]) == .97
    assert int(good["passed"]) and round(float(good["turns"]), 3) == 30.732
    assert round(abs(float(good["last10_signed"])), 3) == 5.123
    pair = meta("phase_pair")["trials"]
    assert [(r["seed"], r["phase"], r["change"], r["first_touch"]) for r in pair] == [
        (845239, 36, .12, .265), (845239, 37, .10, .265)]
    diam = read("diameter")
    groups = [{r["seed"]: r for r in diam if float(r["diameter_mm"]) == d}
              for d in (14.4, 16, 17.6)]
    assert len(diam) == 3*256 and len(groups[0]) == 256
    assert all(g.keys() == groups[0].keys() for g in groups)
    assert all(len({g[s]["loop_sha256"] for g in groups}) == 1 for s in groups[0])
    assert [sum(int(r["passed"]) for r in g.values()) for g in groups] == [182, 223, 220]
    model = meta("diameter")["model"]
    assert round(model["mass_kg"] * 1000) == 35 and round(model["length_m"] * 1000) == 230
    print("02  Fixed tick 13: 61/128. Formula: 111/128. Hindsight: 128/128. Grid: 1928/6144.")
    print("    #845239 switching at 120 vs 100 ms: floor at 0.970 s vs 30.732 turns.")
    print("    Diameter 14.4 / 16 / 17.6 mm at 35 g: 182 / 223 / 220 of 256 each.")


def reverse():
    rows = read("reverse_drop")
    assert len(rows) == 6144 and all(not int(r["passed"]) and not int(r["reverse_pass"])
                                     and 0 < float(r["floor_s"]) < 60 for r in rows)
    assert max(float(r["floor_s"]) for r in rows) == 55.975
    clip = only(rows, seed=845321, phase=34)
    assert round(float(clip["peak_from_drop"]), 3) == .637 and float(clip["floor_s"]) == .645
    print("03  From release, reverse order: 0/6144. #845321 tick 34: 0.637 reverse turns, floor 0.645 s.")


def tempo():
    rows = read("timing")
    base = {r["seed"]: float(r["last10"]) for r in rows if r["mode"] == "normal"}
    assert len(base) == 32
    for mode, expected, ratio in [("ms100", 20, 1.198), ("ms80", 0, None), ("ms160", 32, .749)]:
        group = [r for r in rows if r["mode"] == mode]
        assert len(group) == 32 and {r["seed"] for r in group} == base.keys()
        assert all(float(r["seconds"]) == 60 and float(r["cut_s"]) >= 10 for r in group)
        speed = [float(r["last10"])/base[r["seed"]] for r in group if int(r["maintained"])]
        assert len(speed) == expected and sum(bool(r["floor_s"]) for r in group) == 32-expected
        if speed:
            assert round(median(speed), 3) == ratio
        comparison = f"median paired speed ratio {ratio}" if speed else "all hit the floor"
        print(f"04  {mode}: {len(speed)}/32, {comparison}.")
    print("    Initial response at 20, 80 and 120 ms (°):", [round(x, 3) for x in READINGS["opening"]["index_flexion_deg"]])


def first_hour():
    selected = {r["seed"] for r in read("phase48") if r["phase"] == r["chosen"] and int(r["passed"])}
    rows = read("survival")
    assert len(rows) == 111 and {r["seed"] for r in rows} == selected
    assert all(int(r["seconds"]) == 3600 for r in rows)
    assert sum(not r["floor_s"] for r in rows) == sum(int(r["maintained"]) for r in rows) == 84
    late = max((r for r in rows if r["floor_s"]), key=lambda r: float(r["floor_s"]))
    assert late["seed"] == "845296" and float(late["floor_s"]) == 3569.92
    assert round(float(only(rows, seed=845230)["turns"]), 2) == 1855.34
    print("05  From release: 84/111 reached 3600 s. #845296 fell 30.08 s short. #845230: 1855.34 turns.")


def contact():
    kick = [r for r in read("kick") if float(r["speed_mps"]) == .1 and int(r["baseline_pass"])]
    assert len(kick) == 111 and sum(int(r["passed"]) for r in kick) == 111
    assert {r["seed"] for r in kick} == {r["seed"] for r in read("survival")}
    assert sum(float(r["mm_50"]) <= 8 and float(r["deg_50"]) <= 5 for r in kick) == 54
    probe = only(kick, seed=845233)
    assert [round(float(probe[key]), 2) for key in ("mm_50", "deg_50")] == [8.70, 8.54]
    print(f"06  Light push: 111/111 passed, 54 near at 58.10 s. #845233 thumb gap "
          f"{READINGS['nudge']['thumb_difference_deg']:.3f}° at 11.06 s, then 8.70 mm / 8.54°.")
    # These illustrative numbers are deliberately separate from the measured thumb angles.
    assert .1 * 1800 == 180
    def command(actual, speed):
        return (37-actual) - .1*speed
    assert command(27, 0) > command(33, 0) > command(33, 10)
    print("    Illustration only: drift 0.1 mm × 1800 = 18 cm. PD example, errors 4° vs 10°.")
    feedback = read("stability/feedback")
    paired = []
    for mode, passed, floors in [("normal", 348, 0), ("noPD", 0, 337)]:
        group = [r for r in feedback if r["mode"] == mode]
        quiet = [r for r in group if float(r["kick"]) == 0]
        assert len(quiet) == 174 and all(r["motion_sha"] == r["nominal_hash"] for r in quiet)
        assert {r["pose"] for r in quiet} == {"4", "8"}
        key = lambda r: (r["seed"], r["pose"], r["state"], r["nominal_hash"])
        trials = [r for r in group if abs(float(r["kick"])) == .1]
        assert len(trials) == 348 and len({r["seed"] for r in trials}) == 87
        assert {(key(r), float(r["kick"])) for r in trials} == {
            (key(r), dv) for r in quiet for dv in (-.1, .1)}
        paired.append({key(r) for r in quiet})
        assert sum(bool(r["floor_s"]) for r in trials) == floors
        assert sum(bool(r["w10"]) and abs(float(r["w10"])) >= 1 and
                   (not r["floor_s"] or float(r["floor_s"]) > 10) for r in trials) == passed
    assert paired[0] == paired[1] and len(paired[0]) == 174
    assert float(only(feedback, seed=9142700, pose=8, mode="noPD", kick=.1)["floor_s"]) == 1.4
    print("    87 states × 2 phases × 2 directions. Live feedback: 348/348. Torque replay: 0/348.")
    print("    337 hit the floor, 11 missed the turn threshold. #9142700: 1.40 s.")
    flights = read("stability/flight")
    a, b = [{int(r["elapsed_ms"]): r for r in flights if float(r["delta_v"]) == v} for v in (0, .1)]
    assert all(not d[j]["contacts"] for d in (a, b) for j in (5, 10, 15, 20))
    def dx(j):
        return float(b[j]["x_mm"]) - float(a[j]["x_mm"])
    assert abs(dx(20) - 2) < 1e-8 and round(dx(75), 4) == -.0593
    first = [min(float(r["step_from_s"]) for r in d.values() if "thumb" in r["contacts"]) for d in (a, b)]
    assert [round((x-9.62)*1000) for x in first] == [70, 60]
    print("    #845230, nudge at 9.620 s: Δx 2 mm at +20 ms, −0.0593 mm at +75 ms. Thumb +70/+60 ms.")
    responses = read("stability/response")
    for mode, expected in [("axial", [.009, -3.246]), ("cross", [-4.034, .445])]:
        group = [r for r in responses if r["mode"] == mode]
        assert len(group) == len({(r["seed"], r["pose"], r["speed"]) for r in group}) == 1392
        impulses = [round(mean(float(r[key])*math.copysign(1, float(r["speed"])) for r in group), 3)
                    for key in ("normal20", "tangent20")]
        assert impulses == expected
        print(f"    {mode}, n={len(group)}, mean 20 ms normal/friction differences (mN·s): {impulses}.")


def omit():
    samples = read("omit")
    base = {r["seed"] for r in read("timing") if r["mode"] == "normal"}
    for code, expected in [("delete", 29), ("extend", 32)]:
        for pose in range(8):
            group = [r for r in samples if r["mode"] == code and int(r["pose"]) == pose]
            assert len(group) == 32 and {r["seed"] for r in group} == base
            assert sum(int(r["maintained"]) for r in group) == (expected if pose == 7 else 0)
    slow = only(samples, seed=845244, mode="extend", pose=5)
    assert not slow["floor_s"] and round(float(slow["last10"]), 3) == .012
    print("07  Skip pose 8: 29/32 at 840 ms, 32/32 at 960 ms. Other extensions: 0/32 each.")
    ready = {r["seed"]: r for r in read("catch_check") if int(r["ready"])}
    assert len(ready) == 112
    successes = []
    for poses, kept, active in [(8, 104, 82), (7, 105, 54)]:
        group = [r for r in read("hour78") if int(r["poses"]) == poses and r["seed"] in ready]
        assert len(group) == 112 and {r["seed"] for r in group} == ready.keys()
        assert all(r["prefix_sha"] == ready[r["seed"]]["prefix_sha"] for r in group)
        assert sum(not r["floor_s"] or float(r["floor_s"])-float(r["cut_s"]) > 600 for r in group) == kept
        wins = {r["seed"] for r in group if int(r["active_hour"])}
        assert len(wins) == active
        successes.append(wins)
    shared = successes[0] & successes[1]
    assert len(shared) == 41 and "1034214" in shared
    lift = read("lift")
    full, seven = [{r["seed"]: r for r in lift if int(r["mask"]) == i} for i in (31, 0)]
    assert full.keys() == seven.keys() == ready.keys()
    assert [int(float(d["1034214"]["first130"])) for d in (full, seven)] == [135, 150]
    heights = [round(float(d["1034214"]["mm_120"]), 3) for d in (full, seven)]
    assert heights == [127.598, 119.818]
    assert median(float(seven[s]["first130"])-float(full[s]["first130"]) for s in ready) == 15
    print("    112 paired starts. At 600 s: 104/105 off floor. At 3600 s: 82/54 active, both 41.")
    print(f"    #1034214 heights (mm) {heights}. Crossed 130 mm at +135/+150 ms, median lead 15 ms.")


def segments(spec):
    """Decode relative lengths and roll, joining a block split across the seam."""
    labels = [k+1 for n, k in spec[2] for _ in range(n)]
    assert len(labels) == 48
    off = spec[3] % 48
    labels = labels[-off:] + labels[:-off]
    i = labels.index(1)
    return [(k, 20*len(list(group))) for k, group in itertools.groupby(labels[i:]+labels[:i])]


def fewer():
    variant = meta("sixbest")["chosen"]
    assert variant == ["fingers", 4, 2, 1, 0, 1, 2]
    ready = {r["seed"] for r in read("catch_check") if int(r["ready"])}
    best = [r for r in read("sixbest") if r["seed"] in ready]
    duration = lambda r: float(r["floor_s"])-float(r["cut_s"])
    longest = max(best, key=duration)
    assert longest["seed"] == "1034206" and round(duration(longest), 2) == 1765.71
    check = [r for r in read("refine_confirm") if int(r["ready"]) and r["arm"] == "D"]
    assert len(check) == 43 and sum(int(r["active"]) for r in check) == 14
    cfg = meta("refine_confirm")
    assert cfg["pose_order_from_switch"] == [6,1,2,3,4,5,5,6] and cfg["slot_ms"] == 120
    assert cfg["first_discovery"] == 845267 and all(r["seed"] != "845267" for r in check)
    print("08  6B #1034206: 1765.71 s. 6E: 14/43 ready out of 48 fresh drops.")
    grid = read("fixed_six")
    codes = {"".join(code) for code in itertools.product("123456", repeat=6)}
    assert len(grid) == len(codes) == 46656 and {r["code"] for r in grid} == codes
    assert Counter(r["reason"] for r in grid) == {"floor": 42661, "slow": 3994, "pass": 1}
    assert all(float(r["stop"]) <= 10 for r in grid if r["reason"] != "pass")
    assert only(grid, code="123456")["reason"] == "pass"
    assert float(only(grid, code="123454")["stop"]) == .415
    print("    #845267, fixed table: 42661 fell, 3994 slow. Only 123456 passed. 123454 fell at 0.415 s.")
    for prefix, test, n, winner in [
        ("five_blocks", "new", 40, None), ("five_contiguous", "new", 40, None),
        ("five_race", "reserve", 447, "6728293"), ("five_race2", "extra", 143, "7902179")]:
        choice = meta(prefix + "_choice")
        seq = segments(choice["spec"])
        assert len(set(k for k, _ in seq)) == 5 and sum(t for _, t in seq) == 960
        if winner:
            assert seq == [(1,120),(2,120),(3,100),(4,140),(5,180),(4,300)]
        else:
            assert len(seq) == 5
        group = [r for r in read(prefix + "_" + test) if int(r["ready"])]
        assert len(group) == n and [r["seed"] for r in group if int(r["active"])] == ([winner] if winner else [])
        success = f", winner #{winner}" if winner else ""
        print(f"    {prefix}: {int(bool(winner))}/{n}{success}, (pose, ms) {seq}.")
    short = [r for r in read("short_new") if int(r["ready"]) and r["targets"] == "4"]
    peak = max(short, key=lambda r: float(r["stop_s"]))
    assert len(short) == 40 and peak["seed"] == "4215946"
    assert float(peak["stop_s"]) == 21.675 and round(float(peak["net"]), 2) == 10.33
    print("    4 poses, longest in these 40: #4215946, 21.675 s, 10.33 effective turns. No global minimum proved.")


def toy_step(x):
    """A separate rational example. No fitted parameters and no robot claim."""
    assert -1 <= x <= 1
    # For any x in [-1,1], clearance throughout the cycle >= 2-|x| >= 1,
    # advance >= 1/4 turn and F(x) lies in [0,1] inside the initial interval.
    return (x+1)/2, 2-abs(x), (2+x)/4


def staircase(risers, depths):
    """Illustrative tread midpoints only. Inputs are arbitrary normalized lengths."""
    assert len(risers) == len(depths) and all(v > 0 for v in (*risers, *depths))
    return [(sum(depths[:i])+d/2, sum(risers[:i+1])) for i, d in enumerate(depths)]


def conclusion():
    photos = READINGS["photos"]
    assert 3600000 // 960 == 3750
    print(f"09  #845239 tick 37: {photos['times_s']} s, {photos['clockwise_deg_total']:.3f}° clockwise, "
          f"{photos['center_displacement_mm'][-1]:.3f} mm in 3D. One hour = 3750 cycles.")
    x = Fraction(-1)
    sample = [x]
    for _ in range(3):
        x, clearance, turns = toy_step(x)
        assert -1 <= x <= 1 and clearance > 0 and turns >= Fraction(1, 4)
        sample.append(x)
    print("    Illustration only, invariant interval [-1, 1]:", " → ".join(map(str, sample)))
    print("    Hypothetical tread centers only:", staircase([1, 1], [2, 2]), "→", staircase([1, 2], [2, 3]))
    assert 48 * 90 / 180 == 24 and 48 * 7.5 / 180 == 2
    print("    Same rule, new input. Clockwise 90° / 7.5°: +24 / +2 ticks. Start 36 → 12 / 38.")


CHAPTERS = [opening, starts, reverse, tempo, first_hour, contact, omit, fewer, conclusion]
READINGS = json.loads(REFERENCE.read_text("utf-8"))


def suite():
    checks = [
        ["check.py"], ["check_diameter.py", "evidence"], ["audit_reverse_drop.py", "evidence"],
        ["compare_poses.py", "evidence"], ["audit_six.py", "evidence"],
        ["audit_reduced.py", "evidence"], ["audit_stability.py", "evidence/stability"],
    ]
    lines = (ROOT / "SHA256SUMS").read_text("ascii").splitlines()
    files = {line.split("  ", 1)[1] for line in lines}
    allowed = {line[2:] for line in (ROOT / ".gitignore").read_text("utf-8").splitlines()
               if line.startswith("!/") and not line.endswith("/")}
    assert files and len(lines) == len(files) and files | {"SHA256SUMS"} == allowed, "Incomplete release manifest"
    for name in files:
        path = ROOT / name
        assert path.resolve().is_relative_to(ROOT) and not path.is_symlink() and path.is_file(), name
        if name.endswith(".py"):
            compile(path.read_bytes(), name, "exec")
    for cmd in checks:
        print("Checking", *cmd, flush=True)
        subprocess.run([sys.executable, "-B", "-X", "utf8", *cmd], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
    manifest = verify_seeds()
    subprocess.run([sys.executable, "-B", "-X", "utf8", "replay_sample.py"],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    print(f"PASS: {len(files)} file hashes, seven detailed audits, sample references and "
          f"seed index for {len(manifest['tables'])} tables.")


def main():
    if not __debug__:
        raise SystemExit("Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--chapter", type=int, choices=range(1, 10))
    mode.add_argument("--suite", action="store_true")
    args = parser.parse_args()
    print("Offline checks using frozen measurements. No new simulations.")
    check_readings(READINGS)
    for function in ([CHAPTERS[args.chapter-1]] if args.chapter else CHAPTERS):
        function()
    if args.suite:
        suite()
    print("PASS")


if __name__ == "__main__":
    main()
