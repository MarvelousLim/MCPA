# Small 2D Ising simulations, 2026-12-12

Local RTX 4060 Laptop GPU, SM 89, CUDA 12.4.131, GCC 11.4,
RelWithDebInfo. All cases use cooling, auto selection, 128 threads per
block, default detailed sampling, no checkpoint and fresh temporary outputs.
Wall time includes starting and exiting the simulator. The driver excludes
reading and hashing files from its wall clock.

## Single walks

One observation per build at seed 173. The [baseline](small-before.csv)
used 4a148fc with the extra profiling timers. The [updated build](small-after.csv)
changed the replica copies and magnetization transfers. Each scientific
digest matched. Tiny differences are uncertain on this shared machine.

| L | R | Sweeps | Before s | After s | Speedup |
|---:|---:|---:|---:|---:|---:|
| 8 | 128 | 1 | 0.355 | 0.379 | 0.94× |
| 16 | 128 | 1 | 0.388 | 0.409 | 0.95× |
| 16 | 4096 | 10 | 0.711 | 0.617 | 1.15× |
| 16 | 131072 | 1 | 5.876 | 2.397 | 2.45× |
| 32 | 32768 | 10 | 35.285 | 21.933 | 1.61× |

At L=32, replica copying fell from 4.97 to 0.46 seconds, transfer from
2.89 to 0.40 and host statistics from 6.57 to 0.18. Equilibration stayed
near 19.6 seconds. At L=16 and R=131072, host resampling took 0.99 seconds
after the changes. The implementation retains the stable CPU sort and
the original resampling process. Phase times exclude some process overhead.

## Eight consecutive seeds

[Package samples](small-packages.csv) compare the same updated executable
launched eight times or once with `--runs 8`. Seeds 173 through 180 were
repeated in three pairs, reversing order for the middle pair. Ratios divide
median wall times. Each pair matched across all seeds. Timings preceded the final package
collision preflight, which was covered by the final test suite. The package shares
CUDA startup and runs the walks sequentially. The baseline startup alone
cost about 250 ms per process and the tiny populations took less than 1 ms
to allocate, so no allocation pool was added.

| L | R | Sweeps | Separate s | Package s | Speedup |
|---:|---:|---:|---:|---:|---:|
| 8 | 128 | 1 | 2.642 | 0.472 | 5.60× |
| 16 | 128 | 1 | 3.194 | 1.074 | 2.97× |
| 16 | 4096 | 10 | 5.017 | 2.680 | 1.87× |

A run must finish with exactly one terminal full cull. The profile records
actual final energies. At R=128 one of eight L=8 seeds and five of eight
L=16 seeds fell short of the ground state in both modes. Keep these timing
comparisons separate from scientific endpoint qualification. Digests cover
the main scientific columns (excluding clocks and GPU metadata) and every
byte of the aggregate and detailed tables.

## Reproduce

From the repository root, summarize the tracked data or regenerate the
updated measurements. For the before CSV use an independent baseline
executable as the argument to profile_walk.py. A stock 4a148fc executable
provides process and shell timings without the extra profile fields.

```bash
python3 benchmarks/small/summary.py
MCPA_CUDA_ARCHITECTURES=89 ./test.sh all
python3 benchmarks/small/profile_walk.py build/main_2d_ising > build/small-after.csv
python3 -B benchmarks/small/packages.py build/main_2d_ising > build/small-packages.csv
python3 benchmarks/small/summary.py build
```

## Concurrent walks

The next comparison uses the same eight seeds in **one process** for
both routes. The baseline uses `--execution serial`, including the startup
savings measured above. Three pairs per configuration were timed with
order reversed in the middle pair. Results below use the ratio of median
wall times. There were no trials in either route. All output digests
matched across [the 30 packages](concurrent.csv). The hardware and run
settings are the same as above.

| L | R | Sweeps | Request | Group widths | Serial s | Concurrent s | Gain |
|---:|---:|---:|---|---|---:|---:|---:|
| 8 | 128 | 1 | auto | 8 | 0.456 | 0.299 | 1.52× |
| 16 | 128 | 1 | auto | 8 | 0.801 | 0.433 | 1.85× |
| 16 | 128 | 10 | auto | 8 | 1.549 | 0.502 | 3.09× |
| 16 | 512 | 1 | auto | 6 + 2 | 0.922 | 0.557 | 1.66× |
| 16 | 4096 | 10 | batch | 8 | 2.309 | 2.097 | 1.10× |

The R=4096 row is a forced comparison outside the automatic policy.
These local measurements do not establish an optimal threshold for
all devices. The original `packages.py` benchmark measured serial packages
at a6c43a5. Use that version to reproduce the earlier startup comparison.

```bash
python3 benchmarks/small/concurrent_summary.py
python3 -B benchmarks/small/concurrent.py build/main_2d_ising > build/concurrent.csv
python3 benchmarks/small/concurrent_summary.py build/concurrent.csv
python3 benchmarks/small/replay.py /path/to/a6c43a5/main_2d_ising build/main_2d_ising
```

The executable replay compared a6c43a5 with the concurrent implementation
using deterministic timing and GPU metadata and a detailed cap of seven.
All 99 files for 33 walks matched byte for byte. The cases include odd
lattices, an uneven final group, serial and automatic schedules, and two
full L=100 heating walks with R=128, one sweep and forced packed:31.
This last case tests compatibility, not large-population performance.
