"""Offline check of EP07 diameter trials and their three prior reference arms."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

WIDTHS = (14.4, 16.0, 17.6)


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(folder, reference):
    if not __debug__:
        raise SystemExit("This audit requires assertions. Run without -O.")
    meta = json.loads((folder/"diameter.json").read_text(encoding="utf-8"))
    for path, field in [(folder/"diameter.csv", "csv"), (Path(__file__).with_name("diameter.py"), "script"),
                        (Path(__file__).with_name("paired.py"), "paired")]:
        assert sha256(path.read_bytes()).hexdigest() == meta[field+"_sha256"], path
    assert tuple(meta["pattern_order_mm"]) == WIDTHS
    source = read(folder/"diameter.csv")
    rows = {(int(r["seed"]), float(r["diameter_mm"])): r for r in source}
    arms = {"A": set(range(845230, 845358)), "B": set(range(912400, 912528))}
    arms["both"] = arms["A"] | arms["B"]
    assert len(rows) == len(source) == 768
    for seed in arms["both"]:
        triplet = [rows[seed, w] for w in WIDTHS]
        assert len({r["loop_sha256"] for r in triplet}) == 1
        assert all(r["batch"] == ("A" if seed in arms["A"] else "B") for r in triplet)
        for r in triplet:
            assert r["passed"] in ("1", "0")
            if r["first_floor_s"]:
                assert 0 <= float(r["first_floor_s"]) <= 60 and r["passed"] == "0"
            if r["passed"] == "1":
                assert float(r["turns"]) >= 10
    for arm, seeds in arms.items():
        summary = meta["summary"][arm]
        assert summary["trials_per_width"] == len(seeds)
        patterns = Counter("".join(rows[s,w]["passed"] for w in WIDTHS) for s in seeds)
        assert dict(patterns) == summary["pass_patterns"]
        passed = {w: {s for s in seeds if rows[s,w]["passed"] == "1"} for w in WIDTHS}
        for w, v in passed.items():
            assert summary["by_mm"][str(w)] == dict(passed=len(v), gained_vs_16=len(v-passed[16]),
                                                       lost_vs_16=len(passed[16]-v))
        print(arm, "passed in diameter order", [len(passed[w]) for w in WIDTHS])
    ref = {(int(r["seed"]), 16.0 if r["mode"] == "baseline" else 17.6):
           (r["passed"], r["turns"], r["loop_sha256"]) for r in read(reference/"paired.csv")
           if r["mode"] in ("baseline", "thick")}
    ref.update({(int(r["seed"]), 16.0): (r["baseline"], r["baseline_turns"], r["baseline_hash"])
                for r in read(reference/"holdout.csv")})
    assert len(ref) == 384
    for key, expected in ref.items():
        r = rows[key]
        assert (r["passed"], r["turns"], r["loop_sha256"]) == expected, key
    print("All 384 reference trials match.")
    for w in WIDTHS:
        hits = [float(rows[s,w]["first_floor_s"] or "inf") for s in arms["both"]]
        print(w, "no floor at 1, 10, 60 s", [sum(t > end for t in hits) for end in (1, 10, 60)])
    print("845239", [(w, rows[845239,w]["first_floor_s"], rows[845239,w]["turns"]) for w in WIDTHS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=Path("evidence"))
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    check(args.folder, args.reference or args.folder)
