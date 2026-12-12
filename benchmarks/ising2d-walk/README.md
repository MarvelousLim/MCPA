# Paired 2D Ising production timings

The comparison uses the normal simulator, seed 173, 128 threads per block,
the default detailed output cap, fresh temporary directories and no checkpoints.
One run forces `--kernel reference` and the other uses the default. Neither
mode runs trials. The driver requires the same SHA-256 digest for each pair.
It includes the scientific columns of every main row and the complete aggregate
and detailed files. It excludes timing and GPU metadata. The CUDA tests
separately check internal states, including Philox.

## Reproduce

From the engine root with the architecture set for the GPU, run

```bash
MCPA_CUDA_ARCHITECTURES=89 ./test.sh all
python3 benchmarks/ising2d-walk/compare.py > build/walk.csv
timeout 600 python3 benchmarks/ising2d-walk/compare.py --prefix > build/prefix.csv
python3 benchmarks/ising2d-walk/summary.py build/walk.csv build/prefix.csv
```

The complete walks run three pairs per case, reversing execution order in
the middle pair. They must reach the exact requested endpoint with a single
terminal full cull. Wall time includes process startup, initialization, all
shells, output and exit. Equilibration time sums the synchronized per-shell
timer including packing and unpacking. Ratios divide the reference median
by the auto median. Repeats measure timing variation with the same seed.

The separate L=100 comparison times one pair per size from process launch
through the fourth cooling shell. The driver uses line-buffered stdout and
stops its own disposable child after the fourth flushed row. It checks all
four rows and both companion files. These measurements include startup and
the initial open boundary. They exclude shutdown and the rest of the walk.
They cannot predict a complete walk at L=100.

## Local results, 2026-12-12

RTX 4060 Laptop GPU with 32 MiB L2, SM 89, CUDA 12.4.131, GCC 11.4,
RelWithDebInfo. These are local timings on a shared machine. The comparison
is against the original byte kernel. It does not measure a gain relative
to the previous automatic policy.

### Complete walks

[Raw samples and output hashes](samples.csv) cover 18 pairs. Every pair
matched. All 36 tests in `./test.sh all` passed, including checkpoint
recovery in both directions. The full walks used the v1 build before
the final malformed-argument guard. The valid invocations are unchanged.

| L | R | Sweeps | Walk | Auto | Shells | Reference s | Auto s | Equilibration | Overall |
|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| 8 | 4096 | 1 | Cooling | Byte | 42 | 0.357 | 0.358 | 1.20× | 1.00× |
| 8 | 131072 | 1 | Heating | Byte | 44 | 1.055 | 1.085 | 0.91× | 0.97× |
| 16 | 4096 | 10 | Cooling | Byte | 148 | 0.723 | 0.690 | 1.00× | 1.05× |
| 16 | 131072 | 1 | Cooling | Packed | 152 | 6.401 | 6.095 | 1.53× | 1.05× |
| 16 | 131072 | 10 | Heating | Packed | 153 | 12.060 | 8.390 | 2.37× | 1.44× |
| 32 | 32768 | 10 | Cooling | Packed | 554 | 48.079 | 35.610 | 1.65× | 1.35× |

The first three rows run the same byte kernel and show timing noise.
Across this exact mix of 18 walks per mode, total process time fell
from 205.03 to 157.42 seconds (1.30×). Equilibration fell from 115.46 to
68.01 seconds. The remainder was about 89 seconds in each mode.
This mix gives the most weight to the L=32 case. It does not estimate
average speedup across other campaigns.

### First four shells only

Both [prefix pairs](prefix.csv) matched through shell four. Each used ten
sweeps and cooling. The reference ran first. Memory pressure was high during
the large reference run (92 MiB free reported by nvidia-smi). The two runs
can differ in GPU residency and startup cost. Treat these as single paired
observations on this machine.

| R | Group | Reference s | Auto s | Equilibration | Launch through shell 4 |
|---:|---:|---:|---:|---:|---:|
| 4096 | 4096 | 1.754 | 0.640 | 4.81× | 2.74× |
| 131072 | 8192 | 128.633 | 12.804 | 13.14× | 10.05× |

For R=131072, synchronized equilibration fell from 122.24 to 9.30 seconds.
The next validation target is a full production walk on a GPU with enough
uncontended memory, including the later low-acceptance shells.
