"""Compare Potts reference and automatic replica-copy routes."""
import filecmp
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

binary = sys.argv[1] if len(sys.argv) > 1 else "build/main_potts"
with tempfile.TemporaryDirectory(prefix="potts-copy-") as temporary:
    roots = [Path(temporary) / mode for mode in ("reference", "auto")]
    for mode, root in zip(("reference", "auto"), roots):
        env = dict(os.environ, MCPA_OUTPUT_ROOT=str(root),
                   MCPA_DETERMINISTIC_TIMINGS="1",
                   MCPA_DETERMINISTIC_RUN_METADATA="1",
                   MCPA_DETAILED_CAP="7", MCPA_POTTS_COPY=mode)
        start = time.perf_counter()
        result = subprocess.run(
            [binary, "173", "16", "64", "128", "10", "4", "0"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=300, check=True)
        elapsed = time.perf_counter() - start
        print(f"{mode}_seconds={elapsed:.6f}")
        for line in result.stdout.splitlines():
            if line.startswith("Potts optimization"):
                print(line)
    left, right = roots[0] / "2DPotts", roots[1] / "2DPotts"
    names = {path.name for path in left.iterdir()}
    if names != {path.name for path in right.iterdir()} or not all(
            filecmp.cmp(left / name, right / name, shallow=False)
            for name in names):
        raise SystemExit("scientific outputs differ")
    print(f"byte_identical_files={len(names)}")
