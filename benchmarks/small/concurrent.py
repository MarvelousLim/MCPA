"""Measure eight-seed packages, excluding hash checks from wall time."""
import csv
import hashlib
import os
import subprocess
import sys
import tempfile
import time

from profile_walk import digest


def measure(binary, L, R, n, route, count=8):
    with tempfile.TemporaryDirectory() as root:
        env = {k: v for k, v in os.environ.items() if not k.startswith("MCPA_")}
        env["MCPA_OUTPUT_ROOT"] = root
        cmd = [binary, "173", str(L), str(R // 128), "128", str(n), "0",
               "--runs", str(count), "--execution", route]
        start = time.perf_counter()
        log = subprocess.check_output(cmd, env=env, text=True, timeout=180)
        wall = time.perf_counter() - start
        decisions = [dict(t.split("=", 1) for t in s.split() if "=" in t)
                     for s in log.splitlines() if s.startswith("Ising kernel=")]
        seeds = range(173, 173 + count)
        if [int(d["seed"]) for d in decisions] != list(seeds) or any(
                int(d["trial_replicas"]) or int(d["trial_sweeps"]) for d in decisions):
            raise ValueError("unexpected seed order or tuning")
        hashes = [digest(root, seed, L)[0] for seed in seeds]
        return dict(L=L, R=R, sweeps=n, runs=count, requested=route,
                    execution=decisions[0]["execution"], width=decisions[0]["width"],
                    reason=decisions[0]["execution_reason"], wall=wall,
                    sha256=hashlib.sha256("".join(hashes).encode()).hexdigest())


if __name__ == "__main__":
    writer = None
    for case in [(8, 128, 1), (16, 128, 1), (16, 128, 10), (16, 512, 1), (16, 4096, 10)]:
        expected = None
        for i in range(3):
            routes = ["serial", "auto" if case[1] <= 512 else "batch"]
            for route in routes[::1 if i != 1 else -1]:
                result = measure(sys.argv[1], *case, route)
                expected = expected or result["sha256"]
                if result["sha256"] != expected:
                    raise ValueError(f"{case} scientific mismatch")
                result["round"] = i
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, result, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(result)
                sys.stdout.flush()
