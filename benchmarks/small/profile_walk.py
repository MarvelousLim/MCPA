"""Profile whole cooling walks and hash the scientific output."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

CASES = [(8, 128, 1), (16, 128, 1), (16, 4096, 10), (16, 131072, 1), (32, 32768, 10)]


def digest(root, seed, L):
    folder = Path(root) / "2DIsing"
    main, = folder.glob(f"*_run{seed}_main.txt")
    with main.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if [(int(r["E"]), i) for i, r in enumerate(rows) if r["status"] == "terminal_full_cull"] != [(int(rows[-1]["E"]), len(rows)-1)]:
        raise ValueError("wrong endpoint")
    h = hashlib.sha256()
    for row in rows:
        h.update(("\t".join(v for k, v in row.items() if not k.endswith("_seconds")
                            and not k.startswith(("gpu_", "cuda_"))) + "\n").encode())
    for suffix in ("agg_stats", "detailed_stats"):
        file, = folder.glob(f"*_run{seed}_{suffix}.txt")
        h.update(file.read_bytes())
    return h.hexdigest(), rows


def launch(binary, case, count=1, batch=False):
    L, R, n = case
    with tempfile.TemporaryDirectory() as root:
        env = {k: v for k, v in os.environ.items() if not k.startswith("MCPA_")}
        env.update(MCPA_OUTPUT_ROOT=root, MCPA_PROFILE="1")
        logs = []
        start = time.perf_counter()
        for seed in range(173, 174 if batch else 173 + count):
            cmd = [binary, str(seed), str(L), str(R // 128), "128", str(n), "0"]
            if batch:
                cmd.extend(["--runs", str(count), "--execution", "serial"])
            logs.extend(subprocess.check_output(cmd, env=env, text=True, timeout=300).splitlines())
        wall = time.perf_counter() - start
        checks, data = zip(*(digest(root, s, L) for s in range(173, 173 + count)))
        metrics = {}
        for line in logs:
            if line.startswith("profile_seconds "):
                for pair in line.split()[1:]:
                    k, v = pair.split("=")
                    metrics[k] = metrics.get(k, 0) + float(v)
        for k in ("equilibrate", "copy_d2h", "resample", "replica_copy"):
            metrics[k] = sum(float(row[k + "_seconds"]) for rows in data for row in rows)
        return dict(L=L, R=R, final_E="|".join(rows[-1]["E"] for rows in data), sweeps=n, runs=count, batch=int(batch), wall=wall, **metrics,
                    digest=hashlib.sha256("".join(checks).encode()).hexdigest())


if __name__ == "__main__":
    writer = None
    for case in CASES:
        result = launch(sys.argv[1], case)
        if not writer:
            writer = csv.DictWriter(sys.stdout, result, lineterminator="\n")
            writer.writeheader()
        writer.writerow(result)
        sys.stdout.flush()
