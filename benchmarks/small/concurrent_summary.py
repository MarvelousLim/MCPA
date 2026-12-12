"""Summarize paired timings, requiring a stable scientific result per case."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

groups = defaultdict(list)
path = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("concurrent.csv")
with open(path) as f:
    for row in csv.DictReader(f):
        groups[tuple(row[k] for k in ("L", "R", "sweeps", "runs"))].append(row)

print("L R n seeds request width serial_s concurrent_s speedup")
for case, rows in groups.items():
    pairs = {(r["round"], r["execution"]) for r in rows}
    if (len(rows) != 6 or len({r["sha256"] for r in rows}) != 1
            or pairs != {(i, m) for i in "012" for m in ("serial", "batch")}):
        raise ValueError(f"{case}: inconsistent or missing pair")
    a, b = [median(float(r["wall"]) for r in rows if r["execution"] == m)
            for m in ("serial", "batch")]
    batch = next(r for r in rows if r["execution"] == "batch")
    print(*case, batch["requested"], batch["width"], f"{a:.3f} {b:.3f} {a/b:.2f}x")
