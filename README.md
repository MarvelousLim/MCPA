# MCPA · 2D Blume–Capel

This CUDA simulator runs microcanonical population annealing for the
spin-1 Blume–Capel model on a periodic square lattice. It supports cooling,
heating and consecutive seeds. It tracks interaction and crystal-field
energies separately so that both remain available for analysis.

[Build](#build) · [Run](#run) · [Spin storage](#spin-storage) · [Optimizations](#optimizations) · [Output](#output) · [Checkpoints](#checkpoints) · [Tests](#tests)

## Model

For nearest-neighbor bonds on the periodic square lattice, the Hamiltonian is

$$
E = E_J + D E_\Delta,\qquad
E_J=-\sum_{\langle ij\rangle}\sigma_i\sigma_j,\qquad
E_\Delta=\sum_i\sigma_i^2.
$$

Each spin takes one of three values, −1, 0 or +1. The simulator stores
both energy components as integers and converts decimal D to a reduced
fraction. This keeps shell comparisons exact. At each shell a replica
makes L² × `nSteps` attempts. Cooling accepts proposed energies strictly
below the current bound and heating accepts energies strictly above it.
The walk advances the bound and replaces culled replicas with copies
of survivors.

## Build

Use Linux, CMake 3.22 or newer, CUDA 12.4 with cuRAND, and GCC 11.
The CPU tests still need the CUDA toolkit to build. Simulations and GPU
tests require an NVIDIA GPU. From the repository root, run

```bash
./test.sh cpu
cmake --build build --target main_bc
```

The first command configures CMake and runs the CPU tests. The second
builds the simulator. The scripts default to architecture 70. To target
a different GPU, set `MCPA_CUDA_ARCHITECTURES` before configuring
(for example, `export MCPA_CUDA_ARCHITECTURES=89` for an RTX 4060).
Use `CUDACXX` and `CXX` to override the compiler paths.

## Run

Use a fresh output location for each new run. The examples below assume
the default build directory.

```text
./build/main_bc seed L blocks threads nSteps heat D [checkpoint_dir] [checkpoint_hours] [detail_cap] [--runs COUNT] [--execution auto|serial|reset]
```

`L` is the lattice side and the population size is `R = blocks × threads`. `nSteps` is the number of sweeps per energy shell. `D` is a decimal such as `1.96`. Optional positional arguments are read in order. Use `none` as `checkpoint_dir` to disable checkpointing. The defaults are `./checkpoints` and 0.25 hours. A checkpoint interval of `0` saves after each completed shell. `detail_cap` defaults to 100. Set it to `0` to omit detailed rows, `-1` to write every replica matching a shell, or a positive integer to write a deterministic replica-index prefix.

For a small cooling run with L=4, R=32, one sweep per shell, and no checkpointing or detailed rows:

```bash
./build/main_bc 42 4 1 32 1 0 1.96 none 0 0
```

Use `heat=0` for cooling or `heat=1` for heating. A multi-seed package can be started by adding `--runs COUNT`. The default `--execution auto` reuses one CUDA context and runs each seed sequentially. See [Consecutive seed packages](#consecutive-seed-packages) for routes and measured results. `--execution reset` resets CUDA between package seeds and requires at least two seeds.

A package accepts 1 to 1,024 consecutive seeds in the range 0 through INT_MAX. The validated input bounds include `L >= 3`, positive blocks, threads and `nSteps`, `threads <= 1024`, `heat` equal to 0 or 1, and products within signed 32-bit model indexing. Output directories are created recursively. Fresh packages with checkpointing disabled check output paths before running, to avoid replacing existing results.

## Spin storage

Each live spin occupies a 32-bit integer, so the spin array uses
`4 × R × L²` bytes. CUDA updates read four neighbors from this array
and maintain the exact integer energy components. The kernel uses the
same representation throughout the walk.

The [checkpoint writer](lib/checkpoint.cpp) adds one to each spin and
stores the resulting 0, 1 or 2 in two bits. Sixteen sites fit in a 32-bit
word. The spin payload takes `4 × ceil(R × L² / 16)` bytes. Loading expands
the values back to signed integers.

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

### Consecutive seed packages

The execution policy selects how a package of independent seeds uses the CUDA context. It does not combine populations or alter the spin update kernel. L, R, `nSteps`, D and GPU cache size do not affect this route.

| `--execution` | One seed | Two or more seeds | CUDA context between seeds |
|---|---|---|---|
| `auto` (default) | `single` | `serial` | Reused |
| `serial` | `serial` | `serial` | Reused |
| `reset` | Rejected | `reset` | Reset between seeds |

Each package prints the requested and selected route, run index and seed. For example, with four seeds the first line reports `execution_requested=auto execution=serial run=1/4`.

An original-build comparison used four cooling seeds at L=4, R=32, one sweep and D=1.96. All 12 scientific output files matched after excluding shell timing and run-specific GPU memory metadata. On an RTX 4060, elapsed time was 1.664 seconds in separate processes and 0.640 seconds in one package, a 2.60× speedup. This one small-run measurement includes CUDA startup and does not predict gains for large GPU-bound runs. Reproduce it with [`benchmarks/blume-capel-package.py`](benchmarks/blume-capel-package.py).

### Cluster launcher policy

Choose Slurm concurrency from the complete, human-approved array. Use each parameter tuple's own checkpoint and output directory. A matching `.done` marker makes a repeated tuple a no-op. A run resumes a validated current, previous or temporary checkpoint generation. Invalid checkpoint state must fail before output truncation, and orphan output must not be silently replaced. Choose a credible walltime while respecting the cluster's 14-day maximum. Request a high-memory GPU only when the estimated spin, energy-part, statistics, RNG and checkpoint memory needs justify it.

## Output

The executable writes three files under `datasets/2DBlumeEnergyParts`. Names
include heating status, `q3`, rational D, site count N, replica count R,
`nSteps` and seed, for example
`2DBlume_q3_D1.96_N16_R32_nSteps1_run42_main.txt` for cooling.

- `*_main.txt` records shell energy, culling, family measures and shell timing.
- `*_agg_stats.txt` records population-level observables.
- `*_detailed_stats.txt` records per-replica `(E_J, E_delta, M, family_id)` rows. The file also reports the full number of matching replicas. A positive `detail_cap` limits the written rows to a deterministic prefix and labels that sampling policy.

The main output includes family concentration before and after resampling. GPU name, compute capability, CUDA runtime and driver versions, total memory, and free memory before and after simulation setup are recorded once. Subsequent rows use `NA` for these fixed metadata fields.

## Checkpoints

Checkpoints are specific to this Blume–Capel implementation and are written at the clean boundary after resampling. They preserve the packed two-bit spins, exact `E_J` and `E_delta`, rational D and detail cap, genealogy and ordering, shell and output positions, every Philox byte, and both PCG words. The file has a versioned format and CRC-32 validation. On resume, parameters, spin domain, energy parts, family/order ranges and ordering permutation are checked before output files are opened. The program restores the output positions and truncates any post-checkpoint rows before continuing. A completed `.done` run is left unchanged.

Use a separate checkpoint directory for each parameter tuple. `none` disables checkpointing. When checkpointing is disabled, use fresh output names because completed output is not resumable.

## Tests

### CPU oracle tests

Run the named test suite with:

```bash
./test.sh list
./test.sh cpu
./test.sh gpu
./test.sh checkpoint
./test.sh all
```

The CPU oracle exhausts all `3^9 = 19,683` states of the physical L=3 torus and checks the joint `(E_J, E_delta, M)` density of states, symmetries, occupancy identities, rational-D arithmetic, local energy terms, strict shell selection, proposal domain and periodic geometry. The CUDA tests independently check initialization energies and the two-draw Philox update loop in both directions. They require bitwise-equal spins, energy parts, flip counts and full RNG state.

Checkpoint tests cover the versioned format, CRC, current/previous retention, temporary-file recovery, done markers, parameter and semantic validation, invalid-state fail-fast behavior and exact Philox plus PCG continuation. When a GPU is available, a process test kills and restarts a run, then compares aggregate and detailed output bytes and every main column except nondeterministic timing against an uninterrupted run. GPU-only tests may report `SKIPPED` when no CUDA device is available.
