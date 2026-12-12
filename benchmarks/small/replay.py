"""Cross-check a built baseline executable against the current simulator."""
from pathlib import Path
import tempfile
import subprocess
import os
import sys
import filecmp

baseline, candidate = sys.argv[1:]
cases = [
    # Odd lattice, odd replica count, uneven batches and a serial tail.
    (7, 37, 3, 0, 7, ["--execution", "batch:3"]),
    (16, 128, 1, 1, 8, []),
    (8, 128, 1, 0, 9, ["--execution", "serial"]),
    (16, 512, 1, 0, 7, []),
    (100, 128, 1, 1, 2, ["--kernel", "packed:31"]),
]
for L, R, n, heat, count, options in cases:
    with tempfile.TemporaryDirectory() as tmp:
        roots = [Path(tmp) / s for s in ("before", "after")]
        for binary, root, extra in zip((baseline, candidate), roots, ([], options)):
            env = {k: v for k, v in os.environ.items() if not k.startswith("MCPA_")}
            env.update(MCPA_OUTPUT_ROOT=str(root), MCPA_DETERMINISTIC_TIMINGS="1",
                       MCPA_DETERMINISTIC_RUN_METADATA="1", MCPA_DETAILED_CAP="7")
            subprocess.run([binary, "173", str(L), "1", str(R), str(n), str(heat),
                            "--runs", str(count), *extra], check=True, env=env,
                           stdout=subprocess.DEVNULL, timeout=180)
        a, b = [root / "2DIsing" for root in roots]
        paths = {p.name for p in a.iterdir()}
        if (len(paths) != 3 * count or paths != {p.name for p in b.iterdir()}
                or not all(filecmp.cmp(a / p, b / p, shallow=False) for p in paths)):
            raise ValueError(f"mismatch: {L} {R} {n} {heat}")
        print(L, R, n, heat, count, "matched", flush=True)
