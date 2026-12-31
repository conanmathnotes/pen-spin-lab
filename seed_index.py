"""Audit simulation seeds, search seeds and row counts. No numerical packages required."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
MANIFEST = ROOT / "SEEDS.json"

# Endpoints are inclusive. The numbers in yaw48.csv are angles' row indices.
COHORTS = {
    "A": (845230, 845357), "B": (912400, 912527), "C": (1034200, 1034327),
    "six_confirm": (2197300, 2197347), "reduced_new": (4215900, 4215947),
    "reserve": (6728000, 6728511), "extra": (7902100, 7902259),
    "feedback": (9142700, 9142795), "pace": (9234600, 9234663),
    "rescue": (9315600, 9315663),
}
SEARCH = {
    "evo": 74825, "refine": 82035, "five_evolve": 715042,
    "five_polish": 318726, "five_blocks": 520795, "four_evolve": 89451,
    "four_polish": 348038, "five_league": 262815, "five_contiguous": 262815,
    "five_race": 614115, "five_race2": 74754, "short_search": 904169,
}


def compress(seeds):
    """Compact, lossless inclusive ranges. A standalone number is a singleton."""
    groups = []
    for n in sorted(set(seeds)):
        if groups and n == groups[-1][1] + 1:
            groups[-1][1] = n
        else:
            groups.append([n, n])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in groups)


def expand(text):
    result = []
    for part in text.split(","):
        if part:
            a, _, b = part.partition("-")
            result.extend(range(int(a), int(b or a) + 1))
    return result


def read_json(root, stem):
    return json.loads((root / f"{stem}.json").read_text("utf-8-sig"))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def index(root=EVIDENCE):
    domain = {n for a, b in COHORTS.values() for n in range(a, b+1)}
    assert len(domain) == sum(b-a+1 for a, b in COHORTS.values())
    for name, seed in SEARCH.items():
        if name in ("five_race", "five_race2", "short_search"):
            continue  # CLI or source constants. See the explicit commands in README.
        conf = read_json(root, name)
        assert conf.get("seed", conf.get("rand")) == seed, name

    train = sorted(int(r["seed"]) for r in read_rows(root / "paired.csv")
                   if r["mode"] == "baseline" and int(r["passed"]))
    ready = sorted(int(r["seed"]) for r in read_rows(root / "catch_check.csv") if int(r["ready"]))
    assert len(train) == len(set(train)) == 111 and len(ready) == len(set(ready)) == 112
    six = read_json(root, "sixselect")["pools"]
    local = read_json(root, "sixlocal")["pools"]
    # A few early screens stored one row per candidate with a vector of scores.
    # Preserve vector order in the index and check the length of every vector.
    vectors = {
        "sixscreen.csv": train[:6], "sixfine.csv": train[:6],
        "six24.csv": six[0], "six180.csv": six[1],
        "sixpace.csv": read_json(root, "sixpace")["seeds"],
        "sixlocal25.csv": local[0], "sixlocal240.csv": local[1],
    }
    assert train[:6] == list(range(845230, 845236))
    fixed = {
        "fixed_six.csv": [read_json(root, "refine_replay")["seed"]],
        "reverse_contact.csv": [read_json(root, "reverse_contact")["seed"]],
    }
    aggregate = {"hour_events.csv": ready, "matched_4to8.csv": ready[:32]}
    tables = {}
    for path in sorted(root.rglob("*.csv")):
        name = path.relative_to(root).as_posix()
        ids, selected = set(), set()
        total = 0
        for row in read_rows(path):
            total += 1
            if name in vectors:
                assert len(json.loads(row["shots"])) == int(row["n"]) == len(vectors[name])
            elif name not in fixed and name not in aggregate:
                n = int(row["seed"])
                ids.add(n)
                if row.get("ready") == "1":
                    selected.add(n)
        entry = {"rows": total}
        if name == "yaw48.csv":
            assert ids == set(range(24))
            entry["yaw_indices_only"] = compress(ids)
            ids = set()
        elif name in vectors:
            entry["ordered_shot_seeds"] = vectors[name]
            ids = set(vectors[name])
        elif name in fixed:
            ids = set(fixed[name])
        elif name in aggregate:
            entry["aggregate"] = True
            ids = set(aggregate[name])
        assert ids <= domain, name
        if ids:
            entry.update(n=len(ids), drops=compress(ids))
        if selected:
            entry.update(n_ready=len(selected), ready=compress(selected))
        tables[name] = entry

    for path in sorted(root.rglob("*.jsonl")):
        counts = Counter()
        total = 0
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                _, _, seeds, _, outcomes = json.loads(line)
                assert seeds and len(seeds) == len(outcomes), path.name
                counts.update(seeds)
                total += 1
        assert counts and set(counts) <= set(train), path.name
        tables[path.relative_to(root).as_posix()] = {
            "rows": total, "trials": counts.total(), "n": len(counts), "drops": compress(counts),
        }

    # Check that every declared input batch is represented without gaps or duplicates.
    for name, stem in {
        "A": "phase48", "B": "holdout", "C": "catch_check", "six_confirm": "refine_confirm",
        "reduced_new": "short_new", "reserve": "five_race_reserve", "extra": "five_race2_extra",
        "feedback": "stability/cohort", "pace": "stability/pace_cohort", "rescue": "stability/rescue_cohort",
    }.items():
        a, b = COHORTS[name]
        assert expand(tables[stem+".csv"]["drops"]) == list(range(a, b+1)), name
    assert tables["survival.csv"]["drops"] == compress(train)
    assert all(tables[n+".csv"]["drops"] == compress(train[:32])
               for n in ("timing", "jump", "boundaries", "omit"))
    assert tables["lift.csv"]["drops"] == compress(ready)
    assert tables["six_matched.csv"]["drops"] == compress(ready[:32])
    return {
        "intervals": "inclusive, ascending, comma-separated. A single number is one seed.",
        "cohorts": {k: f"{a}-{b}" for k, (a, b) in COHORTS.items()},
        "search_numpy_default_rng": SEARCH,
        "A_passed_60s": compress(train), "C_ready": compress(ready),
        "observations": "A/B donor = first + ((seed - first + 37) % 128)",
        "tables": dict(sorted(tables.items())),
    }


def verify():
    expected = json.loads(MANIFEST.read_text("utf-8"))
    actual = index()
    if actual != expected:
        left, right = expected["tables"], actual["tables"]
        changed = [name for name in sorted(left.keys() | right.keys()) if left.get(name) != right.get(name)]
        raise ValueError(f"Seed manifest mismatch. Affected tables: {changed}")
    return actual


def main():
    if not __debug__:
        raise SystemExit("Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", nargs="?", help="e.g. timing.csv, stability/feedback.csv, five_race_h.jsonl")
    parser.add_argument("--dump", action="store_true", help="Print the freshly derived manifest")
    args = parser.parse_args()
    if args.dump:
        print(json.dumps(index(), indent=2))
        return
    manifest = verify()
    if args.table:
        if args.table not in manifest["tables"]:
            parser.error("Unknown evidence table. See SEEDS.json.")
        entry = manifest["tables"][args.table]
        print(json.dumps(entry))
        for field in ("drops", "ready"):
            if field in entry:
                print(field, *expand(entry[field]))
    else:
        print(f"PASS: {len(COHORTS)} drop batches, {len(SEARCH)} search stages, "
              f"{len(manifest['tables'])} CSV / JSONL files.")


if __name__ == "__main__":
    main()
