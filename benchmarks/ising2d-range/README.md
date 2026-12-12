# 2D Ising packing crossover, 2026-12-12

The pre-v1 auto rule tested here could select a slower kernel for short rows or small
populations. Keep the byte implementation. The next policy experiment is
to use the original byte population footprint relative to cache as well as
L, R and sweep count. Test the transition on the intended GPU before
adopting a cutoff. No runtime policy changed in this audit. The later [v1 walk comparison](../ising2d-walk/README.md) tests the new gate. Use d4b7257 to reproduce the original selector.

## Measured cases

The [samples](samples.csv) cover 33 shapes and sweep counts in both
directions. The following ratios are median reference CUDA event time
divided by median automatic time, including conversions. Below 1 means
a slowdown. These are equilibration calls, excluding setup, resampling
and output.

| L | R | Sweeps | Cooling | Heating |
|---:|---:|---:|---:|---:|
| 8 | 131072 | 1 | 0.27 | 0.27 |
| 8 | 131072 | 100 | 0.97 | 0.96 |
| 16 | 4096 | 10 | 0.78 | 0.96 |
| 16 | 131072 | 10 | 2.37 | 2.35 |
| 32 | 4096 | 10 | 1.41 | 1.55 |
| 100 | 256 | 10 | 1.28 | 1.28 |
| 100 | 4096 | 10 | 5.52 | 5.45 |
| 128 | 4096 | 10 | 6.78 | 6.75 |
| 192 | 4096 | 10 | 4.80 | 4.53 |

L=100 uses a specialized kernel. The other sizes use generic geometry.
Group 0 denotes the original implementation on both sides. Short timings
were noisy, including L=64, R=4096, one sweep. Avoid using marginal ratios
or isolated timing differences to choose a universal cutoff.

## Reproduction

The engine revision was d4b7257 on an RTX 4060 Laptop GPU, driver 610.47,
CUDA 12.4.131, GCC 11.4, SM 89, RelWithDebInfo. From the engine root run

```bash
MCPA_CUDA_ARCHITECTURES=89 ./test.sh cpu
nvcc -ccbin g++-11 -arch=sm_89 -std=c++17 -O2 -DNDEBUG -Iinclude benchmarks/ising2d-range/sweep.cu build/libmcpa_ising2d.a -lcurand -o build/range-sweep
./build/range-sweep > build/range.csv
python3 benchmarks/ising2d-range/summary.py build/range.csv
```

All measured L are multiples of four. The constructed initial pattern
flips one of eight sites in isolation and has energy −L². Checkerboard
inversion gives the heating counterpart at +L². Both runs use strict
boundaries one unit outside the starting shell and identical Philox
streams (seed 173). This is one symmetry-related fixture, not independent
samples of a walk. A warmup and three timed pairs with order reversed on
the second timed pair all matched on spins, energies, flips and Philox
bytes. Timing starts after restoring each population. The matrix limits
large cases to keep the separate validation run bounded. The simulator
never invokes this benchmark.
