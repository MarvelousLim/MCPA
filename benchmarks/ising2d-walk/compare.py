"""Run paired production walks. Invoke from the repository root."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def prefix(cmd, env, shells):
    # Only this disposable, checkpoint-free child is stopped. The simulator
    # flushes all three tables before each shell announcement.
    lines = []
    with subprocess.Popen(["stdbuf", "-oL", *cmd], env=env, text=True,
                          stdout=subprocess.PIPE) as child:
        try:
            for line in child.stdout:
                lines.append(line)
                if line.startswith("shell="):
                    shells -= 1
                    if shells == 0:
                        return "".join(lines), time.perf_counter()
            raise RuntimeError("child exited before the requested prefix")
        finally:
            child.terminate()


def walk(L, R, n, heat, mode, shells):
    with tempfile.TemporaryDirectory() as root:
        env = dict(os.environ, MCPA_OUTPUT_ROOT=root)
        for key in ("MCPA_KERNEL", "MCPA_DETAILED_CAP", "MCPA_DETERMINISTIC_TIMINGS",
                    "MCPA_DETERMINISTIC_RUN_METADATA"):
            env.pop(key, None)
        cmd = ["build/main_2d_ising", "173", str(L), str(R // 128), "128",
               str(n), str(heat), "none"]
        if mode != "auto":
            cmd.extend(["--kernel", mode])
        start = time.perf_counter()
        if shells:
            log, stop = prefix(cmd, env, shells)
        else:
            log = subprocess.check_output(cmd, env=env, text=True, timeout=600)
            stop = time.perf_counter()
        wall = stop - start
        line, = [s for s in log.splitlines() if s.startswith("Ising kernel=")]
        print(line, file=sys.stderr, flush=True)
        route = dict(x.split("=", 1) for x in line.split() if "=" in x)
        if (route["requested"] != mode or route["policy"] != "v1" or
                int(route["trial_replicas"]) or int(route["trial_sweeps"])):
            raise ValueError(line)
        out = Path(root) / "2DIsing"
        main, = out.glob("*_main.txt")
        with main.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        terminal = [int(x["E"]) for x in rows if x["status"] == "terminal_full_cull"]
        if shells:
            for field in ("copy_d2h_seconds", "replica_copy_seconds", "resample_seconds", "shell_seconds"):
                print(field, sum(float(r[field]) for r in rows), file=sys.stderr)
            if len(rows) != shells or terminal:
                raise ValueError("unexpected shell prefix")
        elif terminal != [(2 if heat else -2) * L * L] or rows[-1]["status"] != "terminal_full_cull":
            raise ValueError(f"wrong endpoint {terminal}")
        digest = hashlib.sha256()
        for row in rows:
            fields = [v for k, v in row.items()
                      if not k.endswith("_seconds") and not k.startswith(("gpu_", "cuda_"))]
            digest.update(("\t".join(fields) + "\n").encode())
        for suffix in ("agg_stats", "detailed_stats"):
            path, = out.glob(f"*_{suffix}.txt")
            digest.update(path.read_bytes())
        return [route["kernel"], route["reason"], route["group"], len(rows),
                sum(float(x["equilibrate_seconds"]) for x in rows), wall, digest.hexdigest()]


def compare(cases, repeats, shells=0):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("L R sweeps heat round mode kernel reason group shells equilibrate_s wall_s sha256".split())
    for case in cases:
        for i in range(repeats):
            pair = {}
            for mode in (("reference", "auto") if i % 2 == 0 else ("auto", "reference")):
                pair[mode] = walk(*case, mode, shells)
            if pair["reference"][-1] != pair["auto"][-1]:
                raise ValueError(f"scientific output mismatch {case}")
            for mode, result in pair.items():
                writer.writerow([*case, i, mode, *result])
            sys.stdout.flush()
            print(case, i, pair["reference"][-2], pair["auto"][-2], file=sys.stderr)


if __name__ == "__main__":
    cases = [(8, 4096, 1, 0), (8, 131072, 1, 1), (16, 4096, 10, 0),
             (16, 131072, 1, 0), (16, 131072, 10, 1), (32, 32768, 10, 0)]
    if sys.argv[1:] == ["--prefix"]:
        compare([(100, 4096, 10, 0), (100, 131072, 10, 0)], 1, shells=4)
    elif len(sys.argv) == 1:
        compare(cases, 3)
    else:
        sys.exit("usage: compare.py [--prefix]")
