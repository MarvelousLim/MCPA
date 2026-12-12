# Baxter–Wu deterministic packing, 12 December 2026

The port keeps the original sign array between equilibration calls.
It packs each replica into private words for the duration of a call and
runs the same six-neighbor energy rule and curand4 loop. No simultaneous
attempts within a replica are introduced. A partial group is legal.
The service defaults and thresholds are documented in the [engine README](../../README.md#running-the-simulation).

## What was measured

Local RTX 4060 Laptop GPU, 32 MiB L2, SM 89, CUDA 12.4.131, GCC 11.4,
RelWithDebInfo. These are engineering comparisons on one device.

[Complete walks](walks.csv) use the original 50372ca executable and the
new default on seed 173, L=36, R=8192, 128 threads, one sweep, default
detail cap of 1000 and no checkpoints. Each pair was repeated with order reversed.
The digest includes all main columns except timing and GPU metadata, plus
both complete statistics files. All four pairs matched. The driver requires
a full terminal cull at the exact endpoint.

| Direction | Rows | Endpoint | Original wall s | Auto wall s | Total gain | Equilibration gain |
|---|---:|---:|---:|---:|---:|---:|
| Cooling | 689 | −2592 | 11.768 | 8.107 | 1.45× | 4.89× |
| Heating | 692 | +2592 | 11.895 | 8.130 | 1.46× | 4.96× |

[Kernel comparisons](kernels.jsonl) use the separate GPU reference in the
benchmark. Each fixture passed the bytewise spin, energy, statistics and
Philox oracle before timing. Timings are CUDA event medians of three calls
after one warmup, including both conversions. L=36 R=8192 and L=162 R=8192
at one sweep each covered open, frozen and mixed acceptance in both
directions. The observed gains were 4.30–7.49× and 8.41–10.84× respectively.
For L=162 R=4096, ten sweeps, the mixed fixture gave 9.49× cooling
and 10.40× heating. Full walks at L=162 were not timed.

## Reproduction

Run in the engine root with an independently built baseline executable.
The checkpoint test below starts with the small-work reference path and
resumes with forced partial groups. The suite also tests an incomplete
curand4 tail and forced uneven groups in both directions.

```bash
MCPA_CUDA_ARCHITECTURES=89 MCPA_TEST_RESUME_KERNEL=packed:257 ./test.sh all
python3 benchmarks/compare_routes.py /path/to/50372ca/main_bw build/main_bw
python3 benchmarks/bw-auto/summary.py
```

To regenerate the kernel rows, use Bash with `MCPA_KERNEL` unset.

```bash
for preset in smoke working-set packed162; do
    for heat in '' --heat; do
        for regime in open frozen mixed; do
            if [[ $preset == packed162 && $regime != mixed ]]; then continue; fi
            build/benchmarks/mcpa_equilibrate_bench --preset "$preset" --threads 128 \
                --regime "$regime" --warmups 1 --repeats 3 --json $heat
        done
    done
done
```
