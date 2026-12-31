"""Replay selected examples without reproducing a whole cohort or search.

Without --simulate this reads and prints expected rows only. The simulator
runs in memory and needs the separate, pinned unitree/ files. Choose one case
at a time. The long cases may require several minutes and substantial memory.
"""
import argparse
import math
from pathlib import Path
from unittest.mock import patch

from episode import EVIDENCE, ROOT, read, meta, only
from measure_examples import check_inputs

# name: table, row identity, expected keys, fields to verify.
CASES = {
    "start": ("phase48", "seed phase", [(845239, 36), (845239, 37)], "passed floor_s turns"),
    "diameter": ("diameter", "seed diameter_mm", [(845239, d) for d in (14.4, 16., 17.6)],
                 "passed first_floor_s turns"),
    "reverse": ("reverse_drop", "seed phase", [(845321, 34)], "floor_s peak_from_drop"),
    "tempo": ("timing", "seed mode", [(845230, m) for m in ("normal", "ms100", "ms80", "ms160")],
              "maintained floor_s last10"),
    "hour": ("survival", "seed", [(845296,), (845230,)], "maintained floor_s turns"),
    "feedback": ("stability/feedback", "seed pose mode kick",
                 [(9142700, 8, m, v) for m in ("normal", "noPD") for v in (0., .1)],
                 "floor_s w10 active"),
    "flight": ("stability/flight", "seed delta_v elapsed_ms",
               [(845230, dv, t) for t in (20, 65, 75) for dv in (0., .1)],
               "step_from_s contacts x_mm vx"),
    "impulse": ("stability/response", "seed pose mode speed",
                [(9142700, 8, m, v) for m in ("axial", "cross") for v in (-.1, .1)],
                "normal20 tangent20"),
    "omit": ("omit", "seed mode pose", [(845230, "delete", 7), (845230, "extend", 7),
                                        (845244, "extend", 5)], "maintained floor_s last10"),
    "pair-hour": ("hour78", "seed poses", [(1034214, 8), (1034214, 7)], "cut_s active_hour post_turns"),
    "lift": ("lift", "seed mask", [(1034214, 31), (1034214, 0)], "mm_120 first130"),
    "six-b": ("sixbest", "seed", [(1034206,)], "cut_s floor_s active_hour"),
    "fixed": ("fixed_six", "code", [("123454",)], "stop reason"),
    "five-blocks": ("five_blocks_new", "seed", [(4215900,)], "ready active time_s net"),
    "five-contiguous": ("five_contiguous_new", "seed", [(4215900,)], "ready active time_s net"),
    "four": ("short_new", "seed targets", [(4215946, 4)], "ready reason stop_s net"),
}
UNITREE = Path("unitree")


def simulate(case):
    if case == "start":
        from phase48 import worker
        return worker((UNITREE, "original", 845239, 36, 38))
    if case == "diameter":
        import diameter
        diameter.validate(UNITREE)
        # The original experiment distributes jobs in batches of four drops.
        return diameter.run((UNITREE, "A", 845238))
    if case == "reverse":
        from reverse_drop import trial
        return trial((845321, 34, 35))
    if case in ("tempo", "hour"):
        import dynamics
        if case == "tempo":
            return [dynamics.worker((UNITREE, s, mode, 60)) for s, mode in CASES[case][2]]
        return [dynamics.worker((UNITREE, s, "normal", 3600)) for s, in CASES[case][2]]
    if case == "feedback":
        import stability_feedback
        return stability_feedback.test(9142700)["feedback"]
    if case == "flight":
        import stability_check
        return stability_check.free_demo()
    if case == "impulse":
        import stability_impulse
        return stability_impulse.responses(9142700)["response"]
    if case == "omit":
        import omit
        return [omit.test((845230, 36, "delete", 7)), omit.test((845230, 36, "extend", 7)),
                omit.test((845244, 17, "extend", 5))]
    if case == "pair-hour":
        import hour_compare
        ref = read("seven")
        return [hour_compare.measure((1034214, n, only(ref, seed=1034214, mode=m)))
                for n, m in [(8, "normal"), (7, "replace7_late")]]
    if case == "lift":
        import lift
        return lift.trace(1034214)
    if case == "six-b":
        import sixbest
        return [sixbest.trial((1034206, meta("sixbest")["chosen"]))]
    # For the next four cases, use the published *relative* edits, even when
    # the working directory also has a results/ directory from another search.
    import five_family as family
    import sixscreen as sc
    with patch.object(family, "OUT", EVIDENCE):
        if case == "fixed":
            import numpy as np
            # Repeat row 4 in the last slot, with the original split at the seam.
            code = "123454"
            rows = family.original("E")
            schedule = rows[np.asarray([int(x)-1 for x in code])[family.LABEL]]
            # Replay just the first second to locate the 0.415 s floor hit.
            path = sc.trace(845267, schedule, 50)
            end, _, _ = sc.metrics(path)
            return [dict(code=code, stop=end/200, reason="floor" if end < len(path) else "no hit")]
        if case.startswith("five-"):
            import reduced_player
            with patch.object(reduced_player, "OUT", EVIDENCE):
                return [reduced_player.trial((case.replace("-", "_"), 4215900))]
        if case == "four":
            import shorter
            return shorter.test((4215946, {"4": meta("short_tables")["4"]}))
    raise ValueError(case)


def select(case, rows):
    _, names, keys, metrics = CASES[case]
    fields = names.split()
    result = []
    for values in keys:
        identity = dict(zip(fields, values, strict=True))
        match, = [r for r in rows if all(str(r[k]) == str(v) for k, v in identity.items())]
        result.append({k: match[k] for k in fields + metrics.split()})
    return result


def compare(expected, actual):
    for ref, trial in zip(expected, actual, strict=True):
        for key, target in ref.items():
            value = trial[key]
            if str(value) == str(target):
                continue
            try:
                same = math.isclose(float(value), float(target), abs_tol=1e-7, rel_tol=0.)
            except (TypeError, ValueError):
                same = False
            if not same:
                raise AssertionError(f"Different {key} in {trial}: expected {target!r}, got {value!r}")


def main():
    if not __debug__:
        raise SystemExit("Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=CASES)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    if args.simulate:
        if not args.case:
            parser.error("Choose one case to simulate.")
        if Path.cwd().resolve() != ROOT:
            parser.error("Run in the repository root.")
        check_inputs(UNITREE)
    for case in ([args.case] if args.case else CASES):
        reference = select(case, read(CASES[case][0]))
        print(case, "(archived values)")
        for row in reference:
            print(" ", row)
        if args.simulate:
            measured = select(case, simulate(case))
            for row in measured:
                print("  simulated", row)
            compare(reference, measured)
            print("PASS: selected simulation outputs match.")


if __name__ == "__main__":
    main()
