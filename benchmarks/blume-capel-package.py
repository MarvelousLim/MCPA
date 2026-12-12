#!/usr/bin/env python3
"""Compare separate baseline processes with a single-process BC seed package."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

baseline, candidate = sys.argv[1:]
arguments = ["4", "1", "32", "1", "0", "1.96", "none", "0", "0"]
with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    separate, package = root / "separate", root / "package"
    separate.mkdir()
    package.mkdir()
    start = time.perf_counter()
    for seed in range(173, 177):
        subprocess.run([baseline, str(seed), *arguments], cwd=separate,
                       stdout=subprocess.DEVNULL, check=True, timeout=60)
    separate_seconds = time.perf_counter() - start
    start = time.perf_counter()
    log = subprocess.check_output(
        [candidate, "173", *arguments, "--runs", "4", "--execution", "auto"],
        cwd=package, text=True, timeout=120)
    package_seconds = time.perf_counter() - start
    routes = [line for line in log.splitlines() if line.startswith("[MCPA]")]
    if len([line for line in routes if "execution_requested=" in line]) != 4:
        raise RuntimeError("missing per-seed route report")

    before = separate / "datasets/2DBlumeEnergyParts"
    after = package / "datasets/2DBlumeEnergyParts"
    names = sorted(path.name for path in before.iterdir())
    if len(names) != 12 or names != sorted(path.name for path in after.iterdir()):
        raise RuntimeError("expected three output files per seed")
    for name in names:
        left, right = [(directory / name).read_bytes() for directory in (before, after)]
        if name.endswith("_main.txt"):
            def normalized(data):
                rows = []
                for index, row in enumerate(data.decode().splitlines()):
                    columns = row.split("\t")
                    if index:
                        columns[8] = "TIMING"
                        columns[11:18] = ["GPU_METADATA"] * 7
                    rows.append("\t".join(columns))
                return "\n".join(rows) + "\n"
            equal = normalized(left) == normalized(right)
        else:
            equal = left == right
        if not equal:
            raise RuntimeError(f"scientific output mismatch: {name}")
    print(f"matched_files={len(names)} separate_seconds={separate_seconds:.4f} "
          f"package_seconds={package_seconds:.4f} "
          f"speedup={separate_seconds/package_seconds:.2f}x")
