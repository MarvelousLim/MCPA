# MCPA 2D Ising migration

This branch now has an authoritative model target for the conventional
nearest-neighbor Ising model on a periodic square lattice:

\[
H = -\sum_{\langle ij\rangle} s_i s_j, \qquad s_i\in\{-1,+1\}.
\]

The historical `2DIsing` branch name was misleading: its old simulator was a
spin-1 Blume-Capel prototype. That source, old Visual Studio project, cached
notebook, reference tables, and cluster instruction file remain recoverable in
Git history but are intentionally absent from the maintained tree. New work
must use the `mcpa_ising2d` library. Its pure model contract is in
`include/mcpa/ising2d_model.hpp`; its first stochastic CUDA engine interface is
in `include/mcpa/ising2d_cuda.hpp`.

[Which optimization will my run use?](#automatic-route-map)

## Model contract

- The lattice is an `L x L` square torus in row-major order, with `L >= 3`.
- Every spin is exactly `-1` or `+1`.
- The energy counts each horizontal and vertical nearest-neighbor bond once.
- The exact minimum is `-2 L^2`.
- The exact maximum is `2 L^2` for even `L` and `2 L^2 - 4 L` for odd `L`,
  where the periodic antiferromagnetic state is frustrated.
- Cooling is a strict ceiling walk: a candidate is allowed only when `E < U`.
- Heating is a strict floor walk: a candidate is allowed only when `E > U`.
- The model API supplies initial sentinels one integer outside the exact
  spectrum, so the first strict constraint admits every state.

## CUDA engine contract

`DevicePopulationView` and `DeviceEngineView` are non-owning, explicitly typed
production memory views. Spins are replica-major, tracked energies use signed
64-bit `Energy`, accepted flips use unsigned 64-bit `FlipCount`, and generator
storage is the concrete CUDA `curandStatePhilox4_32_10_t` type. One CUDA thread
owns each replica throughout a kernel call.

The RNG-consumption contract is exact and part of this API:

1. `initialize_philox` calls `curand_init(seed, replica, 0, state)` once for
   each replica. It consumes no `curand()` output words.
2. `initialize_population` copies that state to a thread-local value and calls
   `curand()` exactly `L^2` times, in increasing row-major site order. The low
   bit maps `0` to `-1` and `1` to `+1`. It writes full energy, zero flips, and
   the advanced state.
3. `equilibrate` makes exactly `L^2 * sweeps` attempts per replica and consumes
   exactly one `curand()` word per attempt. `word % L^2` selects the site. The
   only Ising proposal is the deterministic sign flip, so there is no proposal
   draw. Rejection still consumes the site-selection word.
4. A cooling proposal is accepted only for `E_candidate < U`; a heating
   proposal only for `E_candidate > U`. Each call replaces `flip_counts[r]`
   with that call's accepted count and always stores the advanced Philox state.
5. `compute_energies` consumes no RNG and does not alter flip counts.

Changing draw count, draw order, low-bit mapping, modulo site selection, or
state write-back is a trajectory compatibility break. CUDA tests implement a
separate reference kernel and compare spins, tracked energies, flip counts, and
every byte of every Philox state for open, frozen, and mixed cooling/heating
trajectories.

Replica resampling has a separate checkpoint-ready PCG32 state consisting of
the two exact 64-bit words `state` and `stream`; it never calls `rand()`.
Seeding and every parent draw update that explicit value. An ordinary shell
uses exactly one PCG32 word per culled child. A terminal full cull and a
no-next-shell result consume no parent words. Cooling selects `max(E < U)` and
then culls `E >= U`; heating selects `min(E > U)` and culls `E <= U`. The host
API distinguishes `ok`, `terminal_full_cull`, and `no_next_shell` and preserves
the full signed-64-bit shell value and exact unsigned cull count.

Physical replica copying is a two-kernel gather/commit through a population-sized
scratch buffer. One warp copies a changed row. Both phases skip unchanged
destinations. This immutable snapshot prevents an in-place child
write from corrupting a source used by another child. Spins and energies are
copied; Philox streams and per-call flip counters stay attached to destination
slots. Thus resampling does not alter the equilibration RNG-consumption
contract above.

## Automatic CUDA kernel selection

Two decisions are automatic. The [package policy](#small-packages-and-profiling)
chooses how many independent seeds share a GPU launch. The kernel policy
chooses the spin representation for a single walk. A concurrent batch uses
the byte representation. Both policies use deterministic rules with no
trial launches or saved timing data. Force the original single-walk update
path with `--execution serial --kernel reference`.

The simulator selects an equilibration kernel once after initialization or
checkpoint restore. The default is `auto`. Append `--kernel MODE` to override
the `MCPA_KERNEL` environment variable for a single run. The library
function `equilibrate` remains the original byte-spin implementation.

| Mode | Behavior |
|---|---|
| `auto` | Use policy v1 below. No trial kernels. |
| `benchmark` | Opt into timing and comparing the byte and packed kernels on disposable copies. |
| `reference` | Always use the byte kernel. No tuning. |
| `packed` | Use the cache-based initial group estimate without timing. |
| `packed:8192` | Force a positive group size, capped at R. No tuning. |

For example, the following commands show the default and override. Use separate
output directories when comparing runs with the same parameters.

```bash
MCPA_OUTPUT_ROOT=auto-run ./build/main_2d_ising 173 100 512 256 10 0 none
MCPA_OUTPUT_ROOT=base-run ./build/main_2d_ising 173 100 512 256 10 0 none --kernel reference
```

Only this engine's binary ±1 spins are supported. Each packed group temporarily
stores 32 spins per word. One thread advances one replica in original order.
The kernel unpacks to the usual byte array before resampling or measurement.
The group size never changes R, L, sweep count, RNG streams, checkpoint schema
or sampling. Both the generic L path and the L=100 specialization use the same
periodic neighbors and strict constraints.

Policy v1 keeps the byte kernel for fewer than 128 replicas, fewer
than one million attempted flips per shell (`R * L² * nSteps`), or a byte
spin population (`R * L²` bytes) strictly smaller than the GPU's L2 cache.
Equality is eligible for packing. This last gate applies only to auto.
For the remaining workloads,
a packed replica occupies `4 * ceil(L² / 32)` bytes. Divide half the active
GPU's L2 size by that footprint, round down to a power of two, then cap at
R. If fewer than 128 rows fit or packed scratch is unavailable, auto uses
the byte kernel. These thresholds are heuristics. The estimate does not
guarantee the fastest group on every GPU. Forced packed modes use a
128-replica floor for the estimate or the requested group, capped at R.

### Automatic route map

For **one seed, 10 sweeps and 32 MiB of L2**, look up the lattice side L
and the replica count R (blocks × threads). `ref` means byte spins.
**Numbers** give the packed group size in replicas, assuming the population and scratch fit in GPU memory.
These are selector predictions, not timings.

| L ↓ / R → | 512 | 4,096 | 8,192 | 32,768 | 131,072 |
|---:|---:|---:|---:|---:|---:|
| 16 | ref | ref | ref | ref | **131,072** |
| 32 | ref | ref | ref | **32,768** | **131,072** |
| 64 | ref | ref | **8,192** | **32,768** | **32,768** |
| 100 | ref | **4,096** | **8,192** | **8,192** | **8,192** |
| 160 | ref | **4,096** | **4,096** | **4,096** | **4,096** |
| 384 | **512** | **512** | **512** | **512** | **512** |

At **L = 100, R = 131,072**, each packed replica takes 1,252 bytes.
Half the cache holds 13,400 replicas. Rounding down gives 8,192, so the
kernel processes 16 groups without changing the population. Look for
`kernel=packed group=8192 reason=cache-estimate` at startup.

Increasing `nSteps` can clear the work threshold. It cannot change whether
the byte population fits in L2. For example, L = 100 and R = 512 still
use byte spins at 100 sweeps. On a GPU with a different L2 size, use the
[selector formula](src/ising2d_tuning.cu) above.

**Several seeds.** With eight seeds, L = 16, R = 128, no checkpoints,
32 MiB L2 and 24 streaming multiprocessors, one sweep gives
`execution=batch` with `width=8`. At 10 sweeps the same package still
batches. At 31 sweeps each walk exceeds one million attempts, so the
[package policy](include/mcpa/ising2d_execution.hpp) runs them serially.
The width counts seeds, while the packed group counts replicas per seed.

### Optional benchmark mode

Only `--kernel benchmark` or `MCPA_KERNEL=benchmark` requests trials. It uses the same small-work cutoff
and tests half, center, double and the trial population, clamped to the
sample. Temporary arrays use at most 384 MiB or half the available memory,
whichever is smaller. It copies at most 32768 replicas and limits trial
sweeps to about 134 million attempts in total, with at least one sweep.
All real shells use all replicas and all requested sweeps.

In benchmark mode each candidate must match the reference on the trial spins, energy, flip
counts and Philox bytes. The tuner compares median CUDA event times from
three runs including packing and unpacking. The packed winner must reduce
time by more than 2%. A mismatch or insufficient trial memory selects the
reference. CUDA execution errors propagate. Forced packed modes fail if
their scratch allocation cannot be satisfied.

The startup log reports policy version, requested mode, kernel, L, R,
sweeps, attempts per replica, spin bytes, selected group (zero means reference), GPU,
trial size, decision reason and selection time. Selection is outside the
per-shell timers. The plan lasts for this process only. Default startup and restart both
report `trial_replicas=0 trial_sweeps=0`. Explicit benchmark mode retunes
from the current boundary on restart.

The [offline size sweep](benchmarks/ising2d-range/README.md) found
slowdowns on small lattices, especially with few sweeps. This motivated
the population gate. See the [complete walk comparison](benchmarks/ising2d-walk/README.md)
for process times and output validation.

### Validation and reproduction

The [complete walk comparison](benchmarks/ising2d-walk/README.md) records
process timings and scientific output hashes for both routes. The L=100,
R=131072, ten-sweep measurement covers the first four cooling shells only.
On the RTX 4060 Laptop GPU the selector used groups of 8192 replicas.

The [independent seed comparison](benchmarks/small/README.md#concurrent-walks)
covers cooling and heating, uneven groups and the serial fallback. Run
`./test.sh all` for the CPU, CUDA, process and checkpoint tests. They check
spins, tracked energies, flip counts, Philox state and restart behavior.

## Functional simulator and output

The production entry point is:

```bash
./build/main_2d_ising seed L blocks threads nSteps heat \
    [checkpoint_dir|none] [checkpoint_every_shells] [--kernel MODE] [--runs COUNT] [--execution MODE]
```

`heat` is exactly `0` for cooling or `1` for heating. `L >= 3`; blocks,
threads, and `nSteps` are positive; their products and the GPU launch limits
are checked before allocation. `blocks * threads` defines the replica count.
The unsigned decimal seed initializes both Philox and the independent host
PCG. Any parse, range, CUDA, directory, allocation, or required-file failure
stops the run with a nonzero exit status.

### Small packages and profiling

To run eight independent seeds (173 through 180) on the same GPU in one
process, use a fresh output directory and append `--runs 8`.

```bash
MCPA_OUTPUT_ROOT=package ./build/main_2d_ising 173 16 1 128 1 0 --runs 8
```

The default is one run. A package uses consecutive seeds, with separate
populations, RNG states, boundaries, family histories, output files and
stopping conditions. The GPU updates several walks in one launch when
eligible. Each seed starts with Philox replica indices 0 through R−1.
Resampling draws only from that seed's survivors. A finished walk skips
all further proposals and consumes no random numbers. Its final full cull
can precede the ground state, especially with small populations.

| `--execution` | Behavior |
|---|---|
| `auto` (default) | Apply the rules below, without timing trial runs. |
| `serial` | Process seeds one at a time in the same CUDA process. |
| `batch` | Request up to 32 simultaneous walks using byte spins. |
| `batch:N` | Request groups of at most N walks, with N from 2 to 32. |

Automatic batching requires at least two seeds, no checkpoints and
`--kernel auto` or `--kernel reference`. It applies when R ≤ 512 and
R × L² × nSteps ≤ 1,000,000 per walk per shell. The width is the minimum of

- the number of runs and 32,
- `ceil(128 × SM_count / R)` to target one block per streaming multiprocessor,
- `floor(L2_bytes / (2 × R × L²))` to keep byte spins within half of L2,
- `floor(32 MiB / (R × L²))` to bound the combined spin allocation.

Widths below two use serial execution. The final group uses the remaining
seeds. A single leftover seed runs serially. Forced batching bypasses the
work and occupancy estimates, with caps of 32 MiB of live spins and 65,536
replicas per group. It rejects checkpoints, packed or timed kernel modes,
and single-seed requests. Auto selects serial execution in those cases.
The startup line for each seed reports the requested and actual execution
and kernel modes, reasons, group width in walks, and packed group size in
replicas. For example, `execution=batch width=8` describes eight independent
walks even though each output still reports its own R.

Before starting a fresh package, the simulator checks for seed overflow
and existing outputs. Checkpoint packages check per seed, skip completed
seeds and resume valid partial states. A failure stops subsequent groups.
Files for active walks may be incomplete on error.

Set `MCPA_PROFILE=1` for one additional line of timing totals per group.
In concurrent mode the equilibration, transfer, replica-copy and shell
timers in each main row describe the shared round. Do not sum those fields
across seeds. Resampling times are per seed. The scientific columns stay
unchanged. See [serial and concurrent timings](benchmarks/small/README.md#concurrent-walks).

Startup covers device discovery and CUDA setup. Allocation includes device
and host buffers. Initialization includes seeding or state upload. Statistics
covers CPU shell and family calculations. Output covers writing and flushing
the tables and printing each shell. The main table's `copy_d2h_seconds`
now includes reducing spins to exact signed magnetizations on the GPU
before transferring those sums, energies and flip counts. Full spin
arrays are still captured for checkpoints. See [measurements and scripts](benchmarks/small/README.md).

### Checkpoint and output behavior

Checkpointing is disabled when the optional argument is omitted or is `none`.
An enabled directory is created recursively; the positive interval defaults to
one completed shell. A checkpoint is taken only after safe replica copying and
output flushing, when GPU spins/energies, host families/order, the strict
boundary, completed-shell count, Philox states, and PCG state all describe the
same offspring population.

`MCPA_OUTPUT_ROOT` selects the root (default `./datasets`). The simulator
recursively creates its `2DIsing` child and writes exactly three common files:

- `{prefix}_main.txt` retains `E`, culling factor, and family concentration as
  its first three columns, then records exact integer `nCull`, a 17-digit
  culling fraction, status, per-shell wall timings, and population genealogy.
  Its first data row also records the GPU name, compute capability, total
  memory, free memory immediately before and after the run allocations, and
  CUDA driver/runtime versions; later rows contain `NA` in those seven fields,
  keeping the table rectangular without repeating run metadata.
- `{prefix}_agg_stats.txt` records exact shell and population count, flip-count
  sum/mean/rate, Ising `|M|` and `M^2`, and pre-resampling shell genealogy.
- `{prefix}_detailed_stats.txt` records shell, replica, family, flips, `M`,
  `|M|`, and `M^2` for the smallest matching replica indices.

`MCPA_DETAILED_CAP` is a validated nonnegative integer (default 100). Its value
and the literal policy `first_replica_indices_at_shell` are written on every
detailed row; detailed output is capped deterministically and is never a
random sample. A successful walk ends immediately after writing exactly one
`terminal_full_cull` row with `nCull=R` and `X=1`. An unexpected
`no_next_shell` before that terminal event is a failed run, preventing an
apparently complete but truncated dataset.

## Checkpoint contract

The model-specific version-2 payload stores `Spin` as exact signed bytes,
`Energy` as signed 64-bit integers, and preserves the complete run identity:
direction, `L`, `N`, `R`, sweeps, unsigned seed, detailed cap, and concrete
Philox-state byte size. It also stores families, sorting permutation, strict
boundary, completed-shell count, all three exact output byte offsets, both
PCG32 words, and every byte of every Philox state.

CRC32 covers the complete serialized payload. Save writes and `fsync`s a
temporary generation, rotates current to retained previous, promotes the
temporary file, and `fsync`s the directory. Load considers current, previous,
and a completed temporary fallback, choosing the valid generation with the
greatest completed-shell count. It rejects identity mismatch, invalid spin or
family domains, a non-permutation order, an even PCG stream, impossible
boundary/counts, wrong array sizes, and any tracked energy that differs from a
full square-torus bond recomputation.

The opaque Philox payload is byte-exact but remains a CUDA/cuRAND ABI object:
continuation assumes a compatible toolkit representation, and a different
`sizeof(curandStatePhilox4_32_10_t)` is rejected. Durable rotation currently
targets the project's POSIX/Linux environment (`fsync` plus atomic `rename`).
Recovery is shell-aligned; work inside an unfinished equilibration shell is
intentionally replayed from the preceding checkpoint.

On resume, each of the three output tables is required to exist and is
truncated to its stored byte offset before append. A clean terminal full cull
writes a synced identity-bearing `.done` marker. A matching completed rerun
returns success before GPU discovery, directory creation, or output opening,
so it cannot overwrite a completed dataset; a mismatched done identity is an
error.

## Build and test

The supported migration toolchain is GCC 11 with CUDA 12.4/nvcc and C++17.
The test entry point configures and builds the authoritative target:

```bash
./test.sh cpu
./test.sh gpu
./test.sh checkpoint
./test.sh all
./test.sh list
```

Each contract runs separately and prints its verdict immediately. Interactive
terminals show **PASSED** in green, **FAILED** in red, and **SKIPPED** in
yellow; redirected output stays plain. Set `MCPA_COLOR=always|never` to
override automatic colour detection. Full captured diagnostics are replayed
only for a failed contract.

`cpu` runs exact model and resampling oracles, `gpu` runs independent CUDA
trajectory/copy tests plus bounded production processes, `checkpoint` runs its
focused category, `all` runs everything, and `list` prints the one-line CTest
names. Successful test runs suppress configure/build chatter and print one
final verdict line per named contract; a failure reveals the captured CMake,
build, or CTest diagnostics. GPU and process test executables exit
with code 77 when no NVIDIA device is accessible; CTest marks that result as
skipped. The CPU suite includes the complete 512-state `L=3` DOS, constructed
states, local flip deltas, geometry, spectrum/sentinels, PCG replay,
terminal/no-next semantics, and signed-64-bit shell extremes. The direct GPU
suite covers initialization, energy, open/frozen/mixed trajectories, immutable
snapshot copying, and complete cooling/heating `L=3` processes with exact
three-file and unique-terminal-row checks. Checkpoint gates cover CPU
roundtrip, CRC corruption, current/previous rotation, temporary recovery, done
identity, semantic rejection, direct-GPU cooling/heating continuation, and
real SIGKILL/restart. The restart tests use deterministic zero timing columns
so all three resumed tables can be compared byte-for-byte with uninterrupted
references; normal production runs continue to record measured wall times.
