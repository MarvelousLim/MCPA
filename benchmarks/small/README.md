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
