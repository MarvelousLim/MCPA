"""Summarize paired results, rejecting incomplete or mismatched samples."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

groups = defaultdict(lambda: defaultdict(dict))
base = Path(__file__).parent
for path in sys.argv[1:] or [base / "samples.csv", base / "prefix.csv"]:
    with open(path) as f:
        for row in csv.DictReader(f):
            case = tuple(row[k] for k in ("L", "R", "sweeps", "heat"))
            pair = groups[case][row["round"]]
            if row["mode"] in pair:
                raise ValueError(f"duplicate {case}")
            pair[row["mode"]] = row

print("L R n heat pairs kernel shells ref_s auto_s equil_speedup total_speedup")
for case, rounds in groups.items():
    pairs = list(rounds.values())
    if (any(set(p) != {"reference", "auto"} for p in pairs)
            or len({r["sha256"] for p in pairs for r in p.values()}) != 1):
        raise ValueError(f"incomplete or inconsistent {case}")

    def times(column):
        return [median(float(p[m][column]) for p in pairs) for m in ("reference", "auto")]

    ref, auto = times("wall_s")
    x, y = times("equilibrate_s")
    print(*case, len(pairs), pairs[0]["auto"]["kernel"], pairs[0]["auto"]["shells"],
          f"{ref:.3f} {auto:.3f} {x/y:.2f} {ref/auto:.2f}")
