#!/usr/bin/env python3
"""Compare separate old 1D Ising processes with one consecutive-seed package."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def scientific_equal(reference, package, seeds):
    for seed in seeds:
        name = f"1DIsing_N8_R128_nSteps1_run{seed}"
        left, right = reference / "datasets/test", package / "datasets/test"
        main_a = list(left.glob(name + "_main.txt"))
        main_b = list(right.glob(name + "_main.txt"))
        if len(main_a) != 1 or len(main_b) != 1:
            raise RuntimeError(f"missing main output for seed {seed}")
        a = main_a[0].read_text().splitlines()
        b = main_b[0].read_text().splitlines()
        if len(a) != len(b):
            raise RuntimeError(f"shell count differs for seed {seed}")
        for row_a, row_b in zip(a, b):
            fields_a, fields_b = row_a.split("\t"), row_b.split("\t")
            keep = list(range(7)) + list(range(8, 13))
            if any(fields_a[i] != fields_b[i] for i in keep):
                raise RuntimeError(f"scientific main row differs for seed {seed}")
        for suffix in ("_agg_stats.txt", "_detailed_stats.txt"):
            file_a, file_b = left / (name + suffix), right / (name + suffix)
            if file_a.read_bytes() != file_b.read_bytes():
                raise RuntimeError(f"{suffix} differs for seed {seed}")


def trial(old_binary, new_binary, round_number):
    with tempfile.TemporaryDirectory(prefix="mcpa-1d-package-") as temp:
        root = Path(temp)
        separate, package = root / "separate", root / "package"
        separate.mkdir()
        package.mkdir()
        seeds = list(range(173, 181))
        order = ("package", "separate") if round_number % 2 else ("separate", "package")
        elapsed = {}
        for route in order:
            start = time.perf_counter()
            if route == "separate":
                for seed in seeds:
                    subprocess.run([old_binary, str(seed), "8", "1", "128", "1"],
                                   cwd=separate, check=True, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE, timeout=60)
            else:
                log = subprocess.check_output(
                    [new_binary, str(seeds[0]), "8", "1", "128", "1",
                     "--runs", str(len(seeds)), "--execution", "auto"],
                    cwd=package, text=True, stderr=subprocess.STDOUT, timeout=60)
                if "execution=serial-package execution_requested=auto width=1" not in log:
                    raise RuntimeError("package route report is missing")
            elapsed[route] = time.perf_counter() - start
        scientific_equal(separate, package, seeds)
        return elapsed


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: seed_package_1d.py ORIGINAL_EXECUTABLE PACKAGE_EXECUTABLE")
    writer = csv.writer(sys.stdout)
    writer.writerow(["round", "separate_seconds", "package_seconds", "speedup"])
    for round_number in range(3):
        times = trial(sys.argv[1], sys.argv[2], round_number)
        writer.writerow([round_number, f"{times['separate']:.6f}",
                         f"{times['package']:.6f}",
                         f"{times['separate'] / times['package']:.3f}"])
        sys.stdout.flush()
