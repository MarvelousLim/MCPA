# MCPA · 2D Potts

This branch implements microcanonical population annealing for the ferromagnetic
q-state Potts model on a periodic square lattice. It supports q = 2, 3, or 4.
Each run evolves R replicas through strict energy shells, resamples
the population, and records main, aggregate, and detailed statistics. This is
the `2DPotts_v2` branch. Its output and checkpoint formats are version 3.

[Build](#build) · [Run](#run) · [Spin storage](#spin-storage) · [Optimizations](#optimizations) · [Output](#output) · [Checkpoints](#checkpoints) · [Tests](#tests)

## Model

Each site has one of q colors, with q ∈ {2, 3, 4}. The lattice has side L,
N = L² sites, and periodic boundaries. Its energy is the negative count of
equal-color nearest-neighbor bonds, counting each undirected bond once:

```
E = -Σ_<ij> [s_i = s_j],       s_i ∈ {0, …, q-1}
```

Local energy uses the four periodic neighbors. One simulation walk holds R
replicas, where R is the product of `blocks × threads`. In each shell, each
replica attempts `N × nSteps` single-site proposals. Cooling accepts proposals strictly below
the current energy bound. Heating accepts proposals strictly above it. Population resampling
uses uniform-with-replacement parent selection and an explicit PCG32 state.
Each replica's CUDA update stream uses Philox.

## Build

Use Linux, CMake 3.22 or newer, CUDA 12.4 with cuRAND, and GCC 11.
The CPU tests still need the CUDA toolkit to build. Simulations and GPU
tests require an NVIDIA GPU. From the repository root, run

```bash
./test.sh cpu
cmake --build build --target main_potts
```

The first command configures CMake and runs the CPU tests. The second
builds the simulator. The scripts default to architecture 70. To target
a different GPU, set `MCPA_CUDA_ARCHITECTURES` before configuring
(for example, `export MCPA_CUDA_ARCHITECTURES=89` for an RTX 4060).
Use `CUDACXX` and `CXX` to override the compiler paths.

## Run

Use a fresh output location for each new run. The examples below assume
the default build directory.

Use this argument order.

```text
./build/main_potts seed L blocks threads nSteps q heat [checkpoint_dir|none [checkpoint_shell_interval]] [--copy MODE]
```

Try a small cooling walk with q = 3 and checkpoints disabled.

```bash
MCPA_OUTPUT_ROOT=./runs ./build/main_potts 173 8 4 128 1 3 0 none
```

Here, `heat=0` means cooling and `heat=1` means heating. L must be at least
2. Blocks, threads, and nSteps must be positive. The program accepts q = 2,
3, or 4. R is `blocks × threads`. The optional checkpoint interval is a
positive number of completed shells and defaults to 1. Without the checkpoint
arguments, checkpointing is disabled.

The default output root is `./datasets`, with files written below
`2DPotts/`. Set `MCPA_OUTPUT_ROOT` to change it. Set
`MCPA_DETAILED_CAP` to control how many matching replicas are written to the
detailed output. It defaults to 100. Use 0 for no detailed rows, -1 for all
matching replicas, or a positive integer for the first matching replica
indices. The value is part of checkpoint identity.

The program prints the selected replica-copy route and reason near startup.
Completed output names include the model, direction, q, N, R, nSteps, and seed.
A completed checkpoint run is recognized by its done marker.

## Spin storage

A spin is a one-byte color index in the range 0 through q − 1. Host
and device spin arrays each use `R × L²` bytes. The update kernel reads
four periodic neighbors directly from the byte array. Both resampling
routes copy those same bytes. Even q = 2 uses this layout.

The [checkpoint writer](lib/potts_checkpoint.cpp) stores the same eight
bits per spin. Energy, update and family arrays use separate 32-bit
integers. Accepted-flip counts use 64-bit integers. Each replica has a
Philox state.

### Compare the five models

The values below are **bits per spin**. Live storage holds the population
between shells. The update column shows what the equilibration kernel
uses. Checkpoint sizes exclude padding, energies, RNG state and metadata.

| Model | Live | Update | Checkpoint | Automatic optimization |
|---|---:|---:|---:|---|
| [1D Ising](https://github.com/MarvelousLim/MCPA/tree/1DIsing#optimizations) | 8 | 8 | 1 | Reuse the CUDA context across seeds |
| [2D Ising](https://github.com/MarvelousLim/MCPA/tree/2DIsing#optimizations) | 8 | 8 or 1 | 8 | Batch small walks or pack one walk in groups |
| [Baxter–Wu](https://github.com/MarvelousLim/MCPA/tree/2DBaxterWu#optimizations) | 32 | 32 or 1 | 2 | Pack groups sized for the GPU cache |
| [Blume–Capel](https://github.com/MarvelousLim/MCPA/tree/2DBlumeCapel#optimizations) | 32 | 32 | 2 | Reuse the CUDA context across seeds |
| [Potts](https://github.com/MarvelousLim/MCPA/tree/2DPotts_v2#optimizations) | 8 | 8 | 8 | Copy resampled replicas with one warp per row |

One bit distinguishes two spin values. Blume–Capel needs three values,
and Potts supports up to four. Even for binary spins, temporary packing
does not remove the live population from GPU memory.

## Optimizations

### Deterministic replica-copy route

The [selector in lib/potts_lib.cu](lib/potts_lib.cu) chooses the copy kernel
from lattice and population size. For valid square lattices, N = L²:

| Lattice side L | R < 128 | R ≥ 128 |
|---|---|---|
| 2–5 (N < 32) | reference | reference |
| 6 or larger (N ≥ 32) | reference | `coalesced` |

After resampling, the coalesced kernel assigns one warp to each replica and
copies its contiguous spin bytes. Unchanged destinations are skipped. The
selected parent mapping, spin-update trajectory, and RNG draws do not change.
The choice is independent of q, nSteps, and GPU cache size.

### Override and example

Append `--copy reference` or `--copy coalesced` to the command to select a
route explicitly. Alternatively, set `MCPA_POTTS_COPY` to `auto`,
`reference`, or `coalesced`. A command-line setting takes precedence over
the environment variable. The default is `auto`. Invalid settings fail before
CUDA setup.

At L = 100 and R = 131,072, look for this startup line.

```text
Potts optimization policy=v1 replica_copy=coalesced requested=auto reason=large-population
```

At L = 5 or R = 127, auto selects the reference route with reason
`small-workload`.

### Measured effect

One matched q = 4 run at L = 16, R = 8,192, and nSteps = 10 took 5.744 s
with the reference copy and 5.124 s with auto on an RTX 4060 Laptop GPU.
The total-run speedup was 1.12×. All three output files matched when timing
and GPU metadata were made deterministic. Other workloads may give different results. Reproduce it with
`python3 benchmarks/copy_route.py`.

## Output

Each run writes three whitespace-delimited files below
`$MCPA_OUTPUT_ROOT/2DPotts/` (or `./datasets/2DPotts/` by default).

- `_main.txt` records energy shell E, culling factor, pre-resampling family
  concentration, exact `nCull`, terminal status, nSteps, shell timing,
  genealogy, and GPU metadata. Metadata appears on the first data row and
  later rows contain NA in those columns. For a terminal full-cull row,
  genealogy describes the unchanged pre-resampling population.
- `_agg_stats.txt` contains only replicas with energy equal to that shell.
  Its population count equals `nCull`. It includes accepted-flip
  sum/mean/rate, moments of the scalar order
  `m = (q × max_color_count / N - 1) / (q - 1)`, and pre-resampling family
  diagnostics.
- `_detailed_stats.txt` records matching shell, replica index, pre-resampling
  family label, accepted flips, and scalar order. It scans indices in
  ascending order and observes `MCPA_DETAILED_CAP`.

All three files join on E. Family concentration is
`sum_f (n_f / population)^2`. Its reciprocal is the effective-family count.
A walk that has no next shell emits no misleading row. A successful walk has
one terminal row. The former split tables, `time.txt`, and per-shell packed
spin samples are not produced.

## Checkpoints

Checkpointing is optional. Supply a directory and an optional positive shell
interval. For example:

```bash
MCPA_OUTPUT_ROOT=./resumable ./build/main_potts 173 8 4 128 1 3 0 ./checkpoints 1
```

Snapshots are taken after replica copying completes and describe the population
entering the next shell. Format `MCPA2DP3`, version 3, preserves byte spins,
exact integer energies, family and order arrays, shell boundary, completed
shell count, detailed-cap identity, output offsets, every Philox byte, and both
words of the PCG32 state. CRC32 covers the header and payload. Saves sync a
temporary file, rotate the previous generation, and retain two generations.
Restart checks current, previous, then a complete temporary generation. Invalid
checkpoint state fails before outputs are opened. A done marker lets a completed
run exit without modifying output files.

Checkpoint identity includes L, N, R, nSteps, seed, q, direction, detailed cap,
and Philox-state size. Loading also verifies that colors are in range, energies
match independent periodic bond sums, families are valid, order is a
permutation, offsets are nonnegative, and the PCG stream is odd.

## Tests

Run the named contracts with:

```bash
./test.sh list
./test.sh cpu         # independent CPU model, output, and checkpoint oracles
./test.sh gpu         # CUDA trajectory and restart oracles
./test.sh checkpoint  # checkpoint contracts, including process restarts
./test.sh all
```

The CPU tests cover exact L = 2 and L = 3 densities of states for q = 2, 3,
and 4, spin domains, periodic geometry, full and local energies, and the q = 2
Ising mapping. They also check strict shell selection in both directions,
terminal behavior, PCG replay, output schemas, row limits and checkpoint recovery.

CUDA tests compare initialization and equilibration against independent
reference kernels for q = 2, 3, and 4. They check every spin, tracked energy,
accepted-flip count, and Philox-state byte, including self-proposals, in
cooling/heating open, frozen, and mixed regimes. The forced coalesced-copy test
checks odd row lengths. CUDA tests report SKIPPED when no GPU is accessible.
Checkpoint tests include direct GPU continuations and bounded killed-process
cooling/heating restarts. The three output files must match uninterrupted runs
byte for byte. The test harness fixes nondeterministic timing fields for that
comparison.

Production spin, energy, resampling, and checkpoint contracts are defined in
the model sources and independent tests. MCPA began as a PhD project with
Lev Shur, Natan Rose, and John Machta.
