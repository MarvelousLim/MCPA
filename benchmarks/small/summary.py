"""Check paired output digests and summarize process wall times."""
import csv
from pathlib import Path
from statistics import median
import sys

base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent


def read(name):
    with (base / f"small-{name}.csv").open() as f:
        return list(csv.DictReader(f))


def key(row):
    return tuple(int(row[k]) for k in ("L", "R", "sweeps"))


def report(rows, before, after):
    if len({r["digest"] for r in rows}) != 1 or len({key(r) for r in rows}) != 1:
        raise ValueError("unmatched scientific output")
    print(*key(rows[0]), rows[0]["runs"], f"{before:.3f} {after:.3f} {before/after:.2f}x")


print("L R n seeds baseline_s optimized_s ratio")
before, after = read("before"), read("after")
if len(before) != 5 or len(after) != 5:
    raise ValueError("expected five single runs per build")
for a, b in zip(before, after):
    report([a, b], float(a["wall"]), float(b["wall"]))
packages = read("packages")
for single in before[:3]:
    rows = [r for r in packages if key(r) == key(single)]
    if len(rows) != 6 or {(r["batch"], r["round"]) for r in rows} != {
            (b, i) for b in "01" for i in "012"}:
        raise ValueError("expected three package pairs")
    report(rows, *(median(float(r["wall"]) for r in rows if r["batch"] == b) for b in "01"))
