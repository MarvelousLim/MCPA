# MCPA · 2D Baxter–Wu

This CUDA simulator runs microcanonical population annealing (MCPA) on a
periodic triangular lattice. It supports cooling and heating, tracks
replica families and measures sublattice order, polarization and structure
factors.

[Build](#build) · [Run](#run) · [Spin storage](#spin-storage) · [Optimizations](#optimizations) · [Output](#output) · [Checkpoints](#checkpoints) · [Tests](#tests)

## Model

The lattice uses an L × L periodic grid with a diagonal in each cell.
Choose L ≥ 3 divisible by three. There are N = L² sites and 2N triangles.
Each spin is −1 or +1. The energy is
$H = -\sum_{\triangle} s_i s_j s_k$, counting each elementary triangle once.
The six triangles touching a site determine its flip energy.

1. Initialize R random replicas. Cooling starts at U = 2N + 2 and heating
   at U = −2N − 2.
2. Attempt N × `nSteps` flips per replica. Accept a proposed energy strictly
   below U for cooling or strictly above U for heating.
3. For cooling, move U to the highest occupied energy below the old bound
   and cull replicas with E ≥ U. For heating, move to the lowest occupied
   energy above the old bound and cull replicas with E ≤ U.
4. Record the culling fraction `X = nCull / R` and shell statistics.
   Replace culled replicas by copies of survivors drawn with replacement.
   Family concentration is the sum of squared family fractions.

The [simulation loop](main/main.cpp) allows up to ten retries across a run
when no survivors remain. Check the final energy as well as X = 1 when
testing for a complete traversal. The exact endpoints are −2N for cooling
and +2N for heating.

## Build

Use Linux, CMake 3.22 or newer, CUDA 12.4 with cuRAND, and GCC 11.
The CPU tests still need the CUDA toolkit to build. Simulations and GPU
tests require an NVIDIA GPU. From the repository root, run

```bash
./test.sh cpu
cmake --build build --target main_bw
```

The first command configures CMake and runs the CPU tests. The second
builds the simulator. The scripts default to architecture 70. To target
a different GPU, set `MCPA_CUDA_ARCHITECTURES` before configuring
(for example, `export MCPA_CUDA_ARCHITECTURES=89` for an RTX 4060).
Use `CUDACXX` and `CXX` to override the compiler paths.

## Run

Use a fresh output location for each new run. The examples below assume
the default build directory.

### Running the simulation

For a small cooling run on an 18 × 18 lattice with 32 replicas, ten sweeps
and no checkpoints, run the following command.

```bash
./build/main_bw 42 18 1 32 10 0 none
```

The full argument order is

```text
./build/main_bw <seed> <L> <blocks> <threads> <nSteps> <heat> \
  [checkpoint_dir|none] [checkpoint_hours] [detailed_limit] \
  [frozen_nsteps_schedule|none] [--kernel auto|reference|packed|packed:N]
```

| Argument | Meaning |
|---|---|
| `seed` | Integer run seed for initialization and resampling |
| `L` | Lattice side, for example 99 or 102 near 100 |
| `blocks threads` | Positive launch dimensions. R = blocks × threads |
| `nSteps` | Sweeps per replica per shell. Use a positive value for production |
| `heat` | 0 for cooling, 1 for heating |
| `checkpoint_dir` | Defaults to `./checkpoints`. Use `none` to disable saving and resume |
| `checkpoint_hours` | Default 0.25 hours. Zero saves at every completed resampling step |
| `detailed_limit` | Default 1,000 per shell. Zero writes only the header, −1 writes every match |
| `frozen_nsteps_schedule` | Default `none`. Optional two-column `ceiling nSteps` file |

Supply earlier positional options before later ones. A frozen schedule
requires `checkpoint_dir=none` and entries for the initial bound and every
energy from −2N through +2N in steps of four. It applies the same sweep
count to every replica at a given bound.

## Spin storage

| Stage | Bits per spin | Layout |
|---|---:|---|
| Live population and reference updates | 32 | One signed integer per site |
| Packed updates | 1 | Temporary 32-bit words, padded per replica |
| [Checkpoint v6](lib/checkpoint.cpp) | 2 | Sixteen sites per 32-bit word, encoding −1 as 0 and +1 as 2 |

The live spin array costs `4 × R × L²` bytes. Packed updates add
`group × 4 × ceil(L² / 32)` bytes of scratch. Packing reduces the data
touched during random spin updates. The full integer array remains
allocated. The checkpoint spin payload uses `4 × ceil(R × L² / 16)`
bytes, plus separate energy, genealogy and RNG data.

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

### Automatic route map

Leave `--kernel auto` enabled for deterministic selection without timing
trials. For a standard build with **10 fixed sweeps and 32 MiB of L2**,
find L and R (blocks × threads) below. L must be divisible by three.
`ref` means the original integer spins. **Numbers** give the packed group
size in replicas, assuming the population and scratch fit in GPU memory.
These are predictions, not timings.

| L ↓ / R → | 512 | 4,096 | 8,192 | 32,768 | 131,072 |
|---:|---:|---:|---:|---:|---:|
| 24 | ref | ref | ref | ref | ref |
| 36 | ref | ref | **8,192** | **32,768** | **65,536** |
| 72 | ref | **4,096** | **8,192** | **16,384** | **16,384** |
| 99 | ref | **4,096** | **8,192** | **8,192** | **8,192** |
| 162 | ref | **4,096** | **4,096** | **4,096** | **4,096** |
| 384 | ref | **512** | **512** | **512** | **512** |

For **L = 99, R = 131,072**, a packed replica takes 1,228 bytes.
Half the cache holds 13,662 replicas, so the selector uses 8,192 at a time.
Look for `kernel=packed group=8192 reason=cache-estimate` at startup.

The [v1 selector](lib/baxterwu_lib.cu) applies these rules once per process.

1. Keep the reference kernel for a frozen schedule file, an experimental
   neighbor-table or grouped-attempts build, L < 36, R < 4,096 or zero sweeps.
2. Keep it if the original spin array (`4 × R × L²` bytes) is smaller than
   L2 or fewer than 128 packed replicas fit in half of L2.
3. Otherwise divide half of L2 by `4 × ceil(L² / 32)` bytes per replica.
   Round down to a power of two and cap at R. Auto falls back to the
   reference kernel if scratch allocation fails.

Once a fixed run has at least one sweep, increasing `nSteps` does not change
this choice. Packing is temporary. Each thread consumes the same Philox
words, including the final partial curand4 draw. Integer spins are restored
before statistics, resampling or checkpointing.

`--kernel` overrides `MCPA_KERNEL`. Use `reference` for the original path,
`packed` for the estimated group with a 128-row floor capped at R, or
`packed:N` for an explicit positive group capped at R. The two experimental
builds reject forced packing. See the [measured comparisons](benchmarks/bw-auto/README.md).

## Output

Each run writes three tab-separated files.

- `{prefix}_main.txt` - entropy-walk/culling data, exact culling count, timing,
  compact post-resampling genealogy metrics, one run-level GPU record, and the
  actual equilibration ceiling, sweep count, all-population acceptance ratio,
  and fixed/frozen schedule policy
- `{prefix}_agg_stats.txt` - shell moments, ordered-branch counts,
  pre-resampling family-cluster diagnostics, and three branch-invariant
  minimum-wavevector structure factors for reweighted correlation length
- `{prefix}_detailed_stats.txt` - deterministic sample of replicas at the shell energy

Legacy columns remain first and in their historical order. New columns are
appended. Detailed rows are the lowest platform-independent SplitMix64 keys of
`(run seed, direction, energy, replica index)`, so selection never depends on
an observable or family. Every row records the pre-resampling family ID,
replica ID, hash and rank, shell and sample populations, inclusion probability,
signed magnetic/polarization components, and all three minimum-wavevector
structure factors. The default is 1000 rows per shell. `-1` is the exact
all-matching mode for small-system validation.

A capped sample is an estimate of the shell distribution. For exact
small-system histograms use `-1`. The filename prefix includes direction, N, R, sweep count and seed.

`main_bw` creates `datasets/2DBaxterWu` under the working directory.
Use separate working directories when comparing runs with identical
parameters. The filename prefix does not include the kernel or sample cap.

The first data row of `_main.txt` records the GPU name, compute capability,
total memory, free memory before and after simulation setup, and CUDA driver and
runtime versions. Later rows contain `NA` in those run-level columns, keeping
the table rectangular without repeating the same information at every energy.
Memory values are stored as exact byte counts. CUDA version integers use the
CUDA API encoding (for example, `12040` means CUDA 12.4). The scientifically
reusable shell-level equilibration time remains the `equilibrate_seconds`
column. The final whole-run timing breakdown remains in the terminal or Slurm
log, and no fourth simulation output file is created.

## Checkpoints

To resume, repeat the same command from the same directory with the same
parameters and sample limit. Use a separate directory for each run.
Checkpoint format 6 stores the aligned post-resampling population, energies,
family labels, sorting order, every Philox state, and the explicit host
resampling RNG. CRC-32 protects the complete payload. Atomic rotation retains
current and previous generations and can recover a completed temporary file.
Cooling and heating tests require an interrupted continuation to match the
uninterrupted physical and RNG trajectory exactly. Timing and live GPU-memory
measurements are not trajectory state and may differ after restart.
Matching `.done` runs exit before opening outputs. If candidate generations
exist but none validate, the executable fails and preserves the existing
tables instead of silently starting a fresh trajectory.

Format-5 and older checkpoints are intentionally rejected. The explicit host
resampling generator also replaces libc `rand()`, so newly compiled runs do not
reproduce the historical parent-selection sequence even with the same seed.
The resampling rule itself is unchanged and new checkpoints preserve its full
state.

## Tests

```bash
./test.sh          # named correctness checks, then an informational GPU benchmark
./test.sh correctness # correctness only, without timing
./test.sh cpu      # fast CPU suite only
./test.sh gpu      # GPU suite; reported as Skipped when no GPU is accessible
./test.sh checkpoint # checkpoint integrity, recovery boundaries, and resume
./test.sh benchmark smoke --regime mixed # timing + bitwise gate only
./test.sh list     # show registered CTest cases
```

Every registered contract prints one verdict as soon as it finishes. Verdicts
are coloured in an interactive terminal (green **PASSED**, red **FAILED**, and
yellow **SKIPPED**) but remain plain text when redirected. Use
`MCPA_COLOR=always|never` to override detection. Failure diagnostics are shown
only for the contract that failed.

### Performance experiments

`./test.sh benchmark smoke` runs a short bitwise-checked equilibration timing.
`./benchmark.sh` remains as a compatibility wrapper for existing experiment scripts.
Timing is informational: performance has no stable pass/fail threshold, while a
trajectory mismatch or invalid benchmark fixture is still a failure.
Use `./optimization/run.sh NAME candidate smoke` to record an experiment and
`./optimization/profile.sh NAME ncu smoke candidate` for a guided Nsight report.
See `optimization/README.md` for the experiment contract and preset ledger.

### HSE cluster build and run

The [build script](scripts/compile.sh), [smoke test](scripts/cluster_smoke.sh)
and [Slurm array](scripts/hse_meta_2DBaxterWu.sh) run from this checkout.
Check the site modules and allocation limits before submission. Preview the
four tasks (two seeds, both directions) without submitting a job.

```bash
bash scripts/hse_meta_2DBaxterWu.sh --paths
MCPA_R=32768 bash scripts/hse_meta_2DBaxterWu.sh --map
```

The array requires an explicit positive `MCPA_R` divisible by 512.
`MCPA_L` defaults to 162 and must be divisible by three and at most 363.
`MCPA_DETAILED_LIMIT` defaults to 1,000. For a cluster run, build with
`bash scripts/compile.sh`, then submit `bash scripts/cluster_smoke.sh --submit`.
After a successful smoke test, submit the reviewed mapping with
`sbatch --export=ALL,MCPA_R=32768 scripts/hse_meta_2DBaxterWu.sh`.
Use `MCPA_REPO_DIR` for a nonstandard submission directory.

Every parameter tuple has an isolated run and checkpoint directory. On rerun,
a `.done` marker makes the launcher exit before `srun`, leaving outputs
unchanged after confirming that all three tables are nonempty. The detailed
limit is part of the run-directory name, so changing it cannot accidentally
reuse another output/checkpoint set. Current, previous, or temporary checkpoint
candidates are delegated to `main_bw`: a valid generation resumes after
truncating outputs to its saved offsets, while an invalid set fails without
modifying them. Outputs without a checkpoint are never silently overwritten.
The launcher stops unless the operator explicitly sets
`MCPA_ALLOW_FRESH_RESTART=1`.

## Authors and references

PhD work with Lev Shchur, Natan Rose, and John Machta.

- [Baxter and Wu, Phys. Rev. Lett. 31, 1294 (1973)](https://doi.org/10.1103/PhysRevLett.31.1294) describes the triangular three-spin model.
- [Rose and Machta, Phys. Rev. E 100, 063304 (2019)](https://doi.org/10.1103/PhysRevE.100.063304) describes microcanonical annealing.

For machine learning applied to phase transitions:
- Sukhoverkhova, D., Mozolenko, V., & Shchur, L. (2025). "Phase probabilities in first-order transitions using machine learning." Physical Review E, 112(4), 044128. https://doi.org/10.1103/PhysRevE.112.044128

For the Blume-Capel model and microcanonical population annealing:
- Mozolenko, V., & Shchur, L. (2024). "Blume-Capel model analysis with a microcanonical population annealing method." Physical Review E, 109(4), 045306. https://doi.org/10.1103/PhysRevE.109.045306

- Mozolenko, V., Fadeeva, M., & Shchur, L. (2024). "Comparison of the microcanonical population annealing algorithm with the Wang-Landau algorithm." Physical Review E, 110(4), 045301. https://doi.org/10.1103/PhysRevE.110.045301

## License

MIT License

Copyright (c) 2024 Lev Shchur, Viacheslav Mozolenko, Natan Rose, John Machta

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS
OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF
OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
