# Workload 6 — Population Fitness Evaluation (specification)

Status: API v6. Phase 1 provides the specification, deterministic table and
population generators, the trusted sequential reference, host-side derivation
of objectives and constraints, memory estimation and the API/ABI. Phases 2–5
implement the four execution modes (sequential, OpenMP, basic CUDA,
optimized CUDA; section 6a). `pcl_popeval_compute` / `pcl_popeval_benchmark`
fully validate their arguments before running. Population size 0 is a valid
no-op and returns `PCL_OK` with no timing samples.

## 1. Problem

The workload evaluates a population of candidate storage placements. It is
modelled on TierMind (github.com/Chandan17kota/PAGP_EL), a multi-objective
data-tiering optimiser whose fitness evaluation dominates its run time.

* N items, K = 3 tiers, P candidates.
* `genes[p*N + i] = x`. Valid genes are 0, 1 and 2. Any gene x ≥ 3 is
  **invalid**: it contributes to no sum and is counted in `INVALID`.
* Tables (row-major, `[i*3 + k]`): `cost`, `wlat` (double, N×3), `bad`
  (uint8 0/1, N×3), `size`, `lam` (double, N), and `current` (uint8 0..2, N).
  All values must be finite and ≥ 0. Every table is validated with a full O(N)
  scan before use.

### 1.1 Raw aggregates (11 per candidate)

| idx | name | definition (over items with a valid gene) |
|---|---|---|
| 0 | STORAGE | Σ cost[i, x] |
| 1 | WLAT | Σ wlat[i, x] |
| 2 | MOVED | Σ size[i] · (x ≠ current[i]) |
| 3+k | GB_k | Σ size[i] · (x = k) |
| 6+k | IOPS_k | Σ lam[i] · (x = k) |
| 9 | CRIT | Σ bad[i, x] (integer count) |
| 10 | INVALID | #{i : x ≥ 3} (integer count, over all items) |

**Guarantees.** The bit-exact guarantee and the error-bound guarantee both
apply to these 11 raw aggregates only. F and G (§1.2) are derived on the host
from the aggregates and carry no separate guarantee.

### 1.2 Derived objectives and constraints (`pcl_popeval_derive`)

These are the TierMind formulas:

```
F0 = STORAGE + mu·MOVED        F1 = WLAT / sum_w        F2 = MOVED
G0     = (STORAGE − B) / B                       (−1 if B = +inf)
G1+k   = (GB_k − C_k) / max(C_k, 1e−12)
G4+k   = (IOPS_k − I_k) / max(I_k, 1e−12)
G7     = CRIT
G8     = (MOVED − M) / max(M, 1e−9)              (−1 if M = +inf)
G9     = INVALID
```

A candidate is feasible when every G ≤ 1e−9. The constants are validated as
follows. B > 0 or +inf. M ≥ 0 or +inf. mu ≥ 0 and finite. sum_w > 0 and
finite. Each C_k > 0 and each I_k > 0, all finite. NaN is always rejected.

## 2. Deterministic generation

All randomness is counter-based, so any element can be computed independently
and the output does not depend on the thread count. The generator is:

```
mix(z)  = splitmix64 finaliser
hash3(seed, stream, index) = mix(mix(mix(seed) ^ stream) ^ index)
unit(h) = (h >> 11) · 2^−53            ∈ [0, 1)
Box–Muller: u1 = 1 − unit(h1) ∈ (0, 1], u2 = unit(h2)
```

### 2.1 Realistic tables (`value_kind = 0`)

* Tier and file-class parameters are copied verbatim from TierMind
  `tiermind/core/params.py`.
  * Profiles: `onprem` and `cloud`.
  * Cloud prices are given in USD and converted at USD_INR = 84.
  * Prices are per epoch (monthly / 30).
* Each item draws a file class by its share. Then:
  * size = exp(ln(median_MB) + 0.8·z) / 1024 GB, with z from Box–Muller.
  * σ is drawn uniformly in [σ_lo, σ_hi] of its class.
* Popularity uses a Zipf(1)-like draw: q = 1/rank, with the rank uniform in
  [1, N].
  * Bursty classes are multiplied by 3 with probability 0.3, and by 1/7
    otherwise.
  * λ = q / Σq · 1000 IOPS.
* Latency (TierMind `latency_matrix`):
  L = read·t_read + (1−read)·t_write, plus (1−seq)(seek + rot/2) on an HDD
  tier, plus io_kb/1024/bw·1000.
* The tables are then:
  * wlat = (1 + 3σ)·λ·L
  * cost = price_k · size
  * bad = (σ ≥ 0.8 ∧ L > 1)
  * current = hash mod 3
* Constants:
  * mu = 0.5
  * sum_w = Σ(1 + 3σ)λ
  * C_k = cap_frac_k · Σsize
  * I_k = 0.8 · iops_k
  * B = (1+φ)·Σ cost[i, current[i]]
  * M = mig_frac · Σsize

**Differences from TierMind (deliberate):**

* The population is a counter-based simplification. TierMind's σ/popularity
  copula is not used, so these tables are **not bit-identical** to TierMind's.
  They are statistically the same kind of tables. The golden-model test checks
  the tier and class parameters, the latency formula and the derive formulas
  against a transcription of TierMind.
* B follows the frozen specification, (1+φ)·base cost. TierMind's
  `budget_for` interpolates between the cheapest and most expensive placement
  (lo + φ(hi − lo)). Only the constant changes; the evaluated aggregates do
  not.

### 2.2 Exact-integer tables (`value_kind = 1`)

These tables are designed so that every aggregate is an integer that double
precision represents exactly, whatever the summation order. That makes
bit-exact validation of the parallel modes possible.

```
cost[i,k] = 1 + 3·(h_c & (2^18 − 1)) + perm_c(i)[k]      ∈ [1, 786432]
wlat[i,k] = 1 + 3·(h_w & (2^18 − 1)) + perm_w(i)[k]      ∈ [1, 786432]
size[i], lam[i] = 1 + (h & 0xFFFF)                       ∈ [1, 65536]
bad[i,k] = bit k of a hash        current[i] = h mod 3
```

`perm(i)` is one of the 6 permutations of {0,1,2}. Because 3·b + perm[k]
takes three different residues mod 3, the three tiers of an item always have
**distinct** costs and latencies, so a wrong-tier lookup always changes the
sum. The maximum is 1 + 3·(2^18 − 1) + 2 = 786432.

The exact-mode constants are:

* mu = 1 and sum_w = N
* C_k = Σsize and I_k = Σlam
* B = ceil((1+φ)·Σ cost[i, current])
* M = floor(mig_frac·Σsize)

**Proof of exactness.** Every term is an integer ≤ 786432 < 2^20. With
N ≤ 2^31 − 1, every partial sum of any subset in any order is an integer
≤ 786432·(2^31 − 1) < 2^51 < 2^53. Every integer of magnitude ≤ 2^53 is
representable in binary64. An addition of two such integers whose result is
≤ 2^53 is therefore exact, and by induction the final sum is the exact integer
for any association order. Parallel, tiled, atomic and tree reductions all
give the same bits.

**Qualification of caller tables.** `exact_validation = 1` is accepted for any
tables that satisfy both conditions, otherwise `PCL_ERR_INVALID_ARGUMENT`
names the offending element or aggregate:

1. Every cost, wlat, size and lam value is an integer in [0, 2^53].
2. For each floating aggregate, the sum of the largest possible terms over all
   items is ≤ 2^53:
   * STORAGE: Σ max_k cost
   * WLAT: Σ max_k wlat
   * MOVED and GB: Σ size
   * IOPS: Σ lam

   This sum-of-max rule bounds every partial sum, so the proof above applies.

### 2.3 Populations (`pcl_popeval_generate_population`)

* `UNIFORM`: each gene is uniform in {0, 1, 2}.
* `NEAR_CURRENT`: gene = current[i]. With probability `param` it is flipped
  to one of the two **other** tiers, chosen uniformly by the same
  deterministic generator.
* `SINGLE_TIER`: every gene of candidate p is p mod 3.
* `invalid_per_candidate = m` sets m distinct positions to an invalid value
  from {3, 7, 255}. The positions are start + j·stride (mod N) with
  gcd(stride, N) = 1.

## 3. Validation

* **Reference.** `pcl_popeval_reference` is sequential. It uses a Neumaier
  compensated sum per floating aggregate and int64 counts for CRIT and
  INVALID.
* **Exact mode.** The uint64 bit patterns of all 11 aggregates must be
  equal. For exact tables the reference itself is checked against an
  independent int64 NumPy oracle (`engine/popeval.int64_oracle`).
* **Bound mode.**
  * Counts must match exactly.
  * Each floating aggregate must satisfy |got − ref| ≤ (γ_{N−1} + 2u + N u²) ·
    Σ|terms| (the same bound as Workload 2).
  * Non-finite results fail.
  * `max_error_ratio` = max |got − ref| / bound.
* **Mutation tests.** The comparator must reject a reference altered by an
  omitted item, a wrong tier for one item, or +1 on any aggregate.

## 4. API v6 (additive)

* `PCL_API_VERSION` = 6. Structs 0–9 are unchanged. New struct IDs 10–18:
  * PopEvalTables (56 B)
  * Constants (80)
  * GenSpec (56)
  * Spec (64)
  * Result (696)
  * TimingQuartiles (32)
  * FieldLayout (40)
  * BuildInfo (608)
  * Memory (112)
* `pcl_struct_field_offset(id, field, out)` reports, per field, its offset,
  size and kind (scalar, array, pointer, struct), and the struct's size,
  alignment and field count (offsetof, sizeof and alignof).
* `engine/native.py` validates every struct field by field when the library is
  loaded, and fails with a message that names the field.
* `tests/data/abi_v5_layout.json` was generated from the unmodified v5 build
  (commit 6dc9ba1) before `pcl_api.h` was edited. It was cross-checked against
  native offsetof, the v5 ctypes classes and the DLL's `pcl_struct_size`.
  Structs 0–9 are compared with it.
* `pcl_build_info` reports:
  * the API and OpenMP versions
  * the CUDA architecture
  * the MSVC and nvcc versions
  * the build type and compile flags
* The other new functions are:
  * `pcl_popeval_generate_tables`
  * `_generate_population`
  * `_reference`
  * `_derive`
  * `_memory_estimate`
  * `_compute` (one untimed evaluation) and `_benchmark` (timed, every
    measured run validated)
* Timing quartiles use linear interpolation (NumPy default). `valid` = 1 only
  with ≥ 8 samples.

### 4.1 Execution spec encoding

Every `PclPopEvalSpec` field uses **0 = default of the mode**, and explicit
values start at 1. The resolved values are reported in `result.resolved`.

| field | values | mode 1 (OpenMP) | mode 2 (CUDA S0) | mode 3 (CUDA opt.) |
|---|---|---|---|---|
| omp_strategy | 1 pop-parallel, 2 item-parallel | default 1 | must be 0 | must be 0 |
| omp_schedule | 1 static, 2 dynamic | default 1 | must be 0 | must be 0 |
| cuda_block_size | multiple of 32 in [32, 1024] | must be 0 | 256 | 256 |
| grid_items | ≥ 1 | must be 0 | auto | auto |
| gene_bytes | 1 or 4 | must be 0 | **4** | 1 |
| tables | 1 resident, 2 re-upload | must be 0 | **2** | 1 |
| cand_tile | 1, 2, 4, 8 | must be 0 | **1** | 2 |
| layout | 1 AoS, 2 SoA | must be 0 | **1** | 2 |
| block_reduce | 1 tree, 2 shuffle | must be 0 | **1** | 2 |
| final_reduce | 1 two-stage, 2 atomics | must be 0 | **1** | 1 |

* In mode 2 (the S0 baseline), the bold values are the only values accepted
  besides 0.
* The mode-3 defaults are provisional until tuning (Phase 3).
* The auto grid is min(ceil(N/block), 4·SMs).
* `reserved[]` must be zero.
* The sequential mode (0) requires every execution field except `population`
  and `exact_validation` to be 0.

## 5. Limits and memory

* 0 ≤ P ≤ 65535 (CUDA grid.y), 1 ≤ N ≤ 2^31 − 1, P·N ≤ 2^31 − 1.
* Every size uses checked uint64 arithmetic. Each allocation is also checked
  against SIZE_MAX. An overflow returns `PCL_ERR_INVALID_ARGUMENT`; nothing
  wraps and nothing is silently reduced.

**Host memory:**

* tables 68N and genes P·N (counted only with `include_caller_buffers`)
* reference 2·88P
* output 88P
* temp: 88·T·P (OpenMP item-parallel); for CUDA modes 4·P·N for the widened
  genes (gene_bytes = 4) plus 72N for the packed AoS table records
  (layout 1). The AoS term was added in Phase 4: the Phase 1 estimate omitted
  the host staging buffer of the packed records.

**Device memory:**

* tables 72N (AoS) or 68N (SoA)
* genes P·N·gene_bytes
* partials 88·grid·ceil(P/T)·T (two-stage only)
* output 88P

**Limits:**

* host_total ≤ 0.8 × available physical RAM (GlobalMemoryStatusEx)
* device_total ≤ 0.9 × free device memory (cudaMemGetInfo)

Exceeding either limit returns `PCL_ERR_OUT_OF_MEMORY` with the byte counts,
before any input buffer is read. A CUDA mode without a usable device returns
`PCL_ERR_CUDA_UNAVAILABLE`; there is no CPU fallback.

## 6. Reporting rules

* `engine/metrics.summarize` still shows the measured timings of a
  `VALIDATION_FAILED` run.
* It never computes a speedup, kernel speedup, efficiency, GFLOP/s or
  throughput for such a run, and a failed sequential run is never used as the
  baseline. This applies to all workloads.
* Smoke, tuning and full benchmark results are kept distinct (Phase 6 driver).

## 6a. Execution modes

**Benchmark protocol (all modes).**

* Warm-up runs are executed but not recorded. CUDA modes use the
  project-wide warm-up policy: at least 500 ms of wall time when warm-up is
  requested.
* Every measured run's output is compared with the reference after the run,
  untimed. `validated_runs` counts the compared runs, and `first_failed_run`
  is the first measured run that failed.
* A failed validation keeps all timings (`VALIDATION_FAILED`).
* Quartiles are only valid with ≥ 8 samples.
* `throughput_mitems` = P·N / median(compute) / 10⁶.

**Mode 0 (sequential).** Each candidate is evaluated over all items in order.
Plain double accumulators are used, plus integer CRIT / INVALID counts.

**Mode 1 (OpenMP).**

* `omp_strategy` 1, population-parallel: `omp for` over the candidates. Each
  candidate is summed by one thread in item order, so the results are
  bit-identical to mode 0.
* `omp_strategy` 2, item-parallel: 4096-item chunks (an internal constant)
  are distributed. Each thread accumulates into its own P×11 row of the
  88·T·P workspace. The rows are combined in thread order.
* `omp_schedule` 1 is `static` and 2 is `dynamic`.
* The actual team size is reported. A build without OpenMP returns
  `OPENMP_UNAVAILABLE`.

**Mode 2 (basic CUDA, S0).** A separate implementation with fixed choices:

* int32 genes, widened on the host before timing.
* AoS tables, re-uploaded with the genes in every run.
* Grid (grid_items, P), with a grid-stride loop per candidate.
* A shared-memory tree reduction per aggregate. It handles any multiple of
  32 by first folding to the largest power of two.
* A deterministic two-stage final reduction. Stage 2 runs one 128-thread
  block per candidate.

**Mode 3 (optimized CUDA).** Every switch is a real code path:

* T ∈ {1,2,4,8} candidates per thread. Each item's table data is loaded once
  and reused from registers.
* Layout: AoS or SoA (the caller arrays, 68N bytes, no staging).
* Genes: uint8 or int32.
* Tables: resident (uploaded once, `table_upload_ms`) or re-uploaded.
* Block reduction: tree or warp shuffle.
* Final reduction: deterministic two-stage or FP64 atomics. The atomic
  output reset is inside the compute interval.

With the S0 switches, mode 3 performs mode 2's arithmetic in the same order,
so the results are bit-identical.

Registers per thread and local memory come from `cudaFuncGetAttributes` of
the instantiated stage-1 kernel. None of the 32 instantiations spills (sm_86,
CUDA 12.6).

A kernel whose register count does not allow the requested block size is
rejected with `INVALID_ARGUMENT`; the block size is never changed. The
measured limits are:

| T | registers/thread | largest block |
|---|---|---|
| 1 | 40–56 | 1024 |
| 2 | 78–96 | 640–768 |
| 4 | 128–142 | 384–512 |
| 8 | 217–218 | 256 |

## 7. Phase plan

| Phase | Content |
|---|---|
| 1 | specification, generators, reference, derive, memory, API v6, ABI checks |
| 2 | sequential mode (mode 0), native comparator, benchmark protocol |
| 3 | OpenMP mode (mode 1): population- and item-parallel, static / dynamic |
| 4 | basic CUDA (mode 2, S0) |
| 5 | optimized CUDA (mode 3) with every switch |
| 6 | experiment driver (smoke / tuning / full, persistence, environment capture) |

## 8. Experiment driver (Phase 6)

`python -m engine.popeval_experiments` (or `scripts/popeval_experiments.py`)
runs the approved bounded matrix:

| Group | Content | Configs |
|---|---|---|
| cells | N ∈ {10⁴, 10⁵, 10⁶} × P ∈ {64, 256, 1024}, without 10⁶ × 1024 | 8 |
| E1 | modes 0–3 at defaults × 8 cells | 32 |
| E2 | OpenMP strategy {pop, item} × schedule {static, dynamic} × threads {1, 2, 4, physical, logical} (duplicates removed) × cells {N10⁶/P64, N10⁴/P1024} | ≤ 40 |
| E3a | mode 3 cumulative ablation S0 → S6 at N10⁵/P1024 | 7 |
| E3b | leave one of S1–S5 out of S5 | 5 |
| E3c | T {1, 2, 4, 8} × block {128, 256} on the S4 switches | 8 |
| E4 | mode 3 defaults, block {64, 128, 256, 512} at N10⁵/P1024 | 4 |

The stages are cumulative:

* S0: mode 2's switches, run through the mode 3 code path.
* S1: resident tables.
* S2: 1-byte genes.
* S3: SoA layout.
* S4: warp shuffle.
* S5: tile T. The driver picks T = 2 or T = 4, whichever E3c configuration
  (T, block 256) has the lower median compute time. If those
  configurations are missing, they run first. The choice and its evidence
  go into the manifest.
* S6: FP64 atomics.

Full runs use realistic on-prem tables and error-bound validation, with
15 repetitions. Warm-up is 1 CPU run, or 2 GPU runs plus the 500 ms minimum.

`--smoke` checks correctness only and writes to `results/popeval/smoke/`. It
uses exact tables, bit-exact validation and 3 repetitions, on N {4099, 100003}
× P {7, 64}. The configurations are:

* modes 0–3 at defaults
* S0, and S6 with T = 2
* one OpenMP configuration per strategy, with threads {1, logical}

**Output files** (one directory per run):

* `results.jsonl`: one fsynced line per finished configuration.
* `manifest.json`: rewritten atomically after every record. It holds the
  request, matrix hash and environment (CPU, RAM, OS, GPU, driver/runtime,
  PclBuildInfo, Python/NumPy, git commit/branch/dirty), plus per-group state
  with missing ids and the S5 choice.
* `results.csv` and `summary.json`.

**Record status:**

| Status | Meaning |
|---|---|
| `completed` | ran and passed validation |
| `failed_validation` | timings kept, never used as a result |
| `failed_error` | native error |
| `skipped_resource` | the memory estimate, including caller buffers, does not fit, or OOM; no input is generated |
| `unavailable` | no CUDA device or no OpenMP |
| `unsupported` | `INVALID_ARGUMENT`, e.g. a block size above the register limit |

**Resume and safety:**

* `--resume DIR` runs only the configurations without a record.
* Resume is refused if the git commit, build or matrix hash differs.
* No configuration is ever shrunk or changed, and no run falls back to the CPU.
* `--dry-run` prints every configuration with its memory estimate and a rough
  time estimate.
