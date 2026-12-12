# MCPA · 1D Ising

This branch simulates microcanonical population annealing for the nearest-neighbor Ising model on a periodic one-dimensional ring. The production program runs on CUDA. It supports cooling, checkpoint recovery and consecutive seed packages.

[Build](#build) · [Run](#run) · [Spin storage](#spin-storage) · [Optimizations](#optimizations) · [Output](#output) · [Checkpoints](#checkpoints) · [Tests](#tests)

## Model

For spins σᵢ ∈ {−1, +1}, the energy is

```text
H = -sum_i sigma_i sigma_(i+1), with periodic indexing.
```

For a ring with N sites and w domain walls, w is even and `E = -N + 2w`. The exact degeneracy at that energy is `g(E) = 2 * binomial(N,w)` for even w. The two uniform configurations are the ground states at `E = -N`.

The engine initializes a population of R replicas, evolves each replica for `nSteps` sweeps of N random-site attempts per sweep, selects energy shells, and resamples surviving replicas. Cooling starts from the outside-spectrum ceiling `U = N + 2`. The strict `E_new < U` rule therefore includes the positive-energy part of both odd and even ring spectra. A completed or fully culled run records one final `culling_factor=1` row and stops.

Parent selection uses an explicit PCG32 state seeded from `run_number`. Parents remain uniform draws with replacement from surviving replicas. This differs from builds using implementation-defined libc `rand()`, so those builds do not generate the same seeded trajectories. Checkpoints retain all PCG32 and Philox state for exact continuation.

## Build

Use Linux, CMake 3.22 or newer, CUDA 12.4 with cuRAND, and GCC 11.
The CPU tests still need the CUDA toolkit to build. Simulations and GPU
tests require an NVIDIA GPU. From the repository root, run

```bash
./test.sh cpu
cmake --build build --target main_1d_ising
```

The first command configures CMake and runs the CPU tests. The second
builds the simulator. The scripts default to architecture 70. To target
a different GPU, set `MCPA_CUDA_ARCHITECTURES` before configuring
(for example, `export MCPA_CUDA_ARCHITECTURES=89` for an RTX 4060).
Use `CUDACXX` and `CXX` to override the compiler paths.

Build the historical L-squared compatibility executable with:

```bash
cmake --build build --target main_1d_ising_legacy_l_squared
```

## Run

Use a fresh output location for each new run. The examples below assume
the default build directory.

The canonical interface takes the ring site count N directly:

```text
./build/main_1d_ising run_number N blocks threads nSteps [checkpoint_dir|none [checkpoint_shell_interval]] [--runs COUNT] [--execution auto|serial]
```

For a small cooling walk with 8 sites, 128 replicas, one sweep per shell, and checkpoints disabled:

```bash
./build/main_1d_ising 173 8 1 128 1 none
```

`R = blocks × threads`, so this example has R=128 replicas. `run_number` is a nonnegative seed. N, blocks, threads, and `nSteps` must be positive, N must be at least 3, threads cannot exceed 1024, and checked products must fit the supported integer range. The first five arguments are required. If a checkpoint directory is supplied, the checkpoint interval defaults to one copied shell.

The program writes to `datasets/test` and stops before simulation if the output files cannot be opened. `--help` prints the command form. The detailed output cap defaults to 100 rows per shell. Set `MCPA_DETAILED_CAP=0` for header-only detailed output or `MCPA_DETAILED_CAP=-1` for every replica matching a shell. Other negative values and malformed integers fail before output creation. The cap is part of checkpoint identity.

The separate `main_1d_ising_legacy_l_squared` executable accepts `L` and sets `N=L²` for old scripts:

```bash
./build/main_1d_ising_legacy_l_squared 173 3 1 128 1 none
```

That command simulates a 9-site ring. It does not create a two-dimensional lattice. Prefer the canonical executable for new runs.

### Seed and cooling rules

Use `--runs COUNT` to process consecutive seeds in one process. For example, `./build/main_1d_ising 173 8 1 128 1 none --runs 8` processes seeds 173 through 180. Each walk has its own RNG state, population, outputs, and stopping condition. Fresh package output names are checked before the package starts. Checkpoint packages resume each seed independently.

## Spin storage

The live ring and CUDA updates use one signed byte per site, or `R × N`
bytes for spins. Each thread advances one replica. Its sites are contiguous
in memory. Initialization, measurement and replica copying use the same
layout.

The [checkpoint writer](src/checkpoint_1d.cpp) stores −1 as a zero bit and
+1 as a one bit. The spin payload takes `ceil(R × N / 8)` bytes. Loading
expands the bits back to bytes before the next update.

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

### Automatic execution routes

The deterministic execution policy selects how consecutive seeds share a process. Ring length N, replica count R, sweep count, and GPU cache size do not affect the route. No timing trials are run.

| Request | Startup `execution` | Startup `reason` |
|---|---|---|
| One seed, default `auto` | `serial` | `single-run` |
| Multiple seeds, default `auto` | `serial-package` | `shared-cuda-context` |
| `--execution serial` | `serial` or `serial-package` | `single-run` or `shared-cuda-context` |

All walks in a package share one CUDA context. The startup line reports requested and selected modes, `width=1`, run count, and reason. A `width` of one means seeds are not being advanced together in one GPU kernel.

For example, the eight-seed command above reports `execution=serial-package`, `execution_requested=auto`, `width=1`, and `reason=shared-cuda-context`.

Sharing a context saves startup time across walks. The update kernel stays the same. `auto` and `serial` are the only accepted execution modes.

## Output

Each run owns three tab-separated files named from N, R, `nSteps`, and `run_number` under `datasets/test`:

- `_main.txt` records energy, culling factor, genealogy summary, exact cull counts, status, `nSteps`, shell equilibration time, and compact post-resampling genealogy. GPU metadata is written on the first data row. Later rows use `NA` in those columns.
- `_agg_stats.txt` records the zero-based shell, selected population, accepted-flip sum, mean and rate, magnetization (`M`, `|M|`, `M²`) sums and means, and family diagnostics from the pre-resampling family snapshot.
- `_detailed_stats.txt` records shell, energy, replica, pre-resampling family, flips, `M`, `|M|`, `M²`, total matching population, detailed cap, and sampling policy. The `first_matching_replica_indices` policy scans indices in ascending order until it reaches the cap.

The current schema is output format version 3. It replaces the historical six split tables and `time.txt`. Automatic compatibility with that older layout is not provided.

## Checkpoints

Checkpointing is off by default. Enable it by providing a directory in the optional sixth positional argument. The default save interval is one copied shell. A positive interval can be supplied as the seventh positional argument:

```bash
./build/main_1d_ising 173 8 1 128 1 checkpoints 1
```

Use literal `none` in place of `checkpoints` to disable checkpointing. A snapshot is written at a population boundary after `updateReplicas` completes, before entering the next cooling shell.

Format `MCPA1DI1/3` stores a one-bit-per-spin checkpoint payload, exact integer energies, family labels and energy order, current shell limit, completed shell count, detailed cap, output offsets for the three live files, the opaque Philox state bytes, and both 64-bit PCG32 state words. CRC32 covers the header and payload. Writes sync a temporary file before rotating the previous generation. Recovery tries current, previous, then complete temporary generations. An invalid checkpoint set fails safely. After clean completion a `.done` marker makes a later invocation exit successfully without changing completed outputs. A changed detailed cap is incompatible with the saved run.

## Tests

```bash
./test.sh cpu
./test.sh gpu
./test.sh checkpoint
./test.sh all
./test.sh list
```

The named CPU oracle tests compare exhaustive and analytic densities of states for odd and even rings, verify the `2^N` state count and twofold ground-state degeneracy, check even domain-wall parity and `E=-N+2w`, compare local flip energy changes with full recomputation, test periodic neighbors, and check strict cooling-shell selection.

CUDA tests use small odd- and even-N fixtures. They compare initialization with an independent Philox reference, recompute tracked energies from every ring, and compare updated spins, energies, and Philox bytes with the inherited trajectory. Without an accessible NVIDIA GPU, CTest reports the GPU tests as `Skipped` with return code 77.

`./test.sh checkpoint` includes CPU round trips, CRC corruption, generation rotation, temporary-file recovery, and done-marker tests. When a GPU is available, it also interrupts and resumes a real process, verifies exact deterministic output fields, checks that changing the detailed cap fails without touching outputs, and confirms completed reruns are no-ops. Shell timing and one-time free-memory metadata may vary between processes.

`test.sh` runs each selected contract separately and emits its verdict. Interactive terminals show `PASSED` in green, `FAILED` in red, and `SKIPPED` in yellow. Set `MCPA_COLOR=always` or `MCPA_COLOR=never` to override color detection. Captured diagnostics are printed after a failure.
