# Parallel Computing Laboratory

A benchmarking and experimentation platform that runs the **same computation** three ways:

* **Sequential CPU**: single-threaded C++
* **Parallel CPU**: multi-threaded C++ with OpenMP
* **GPU**: NVIDIA CUDA kernels

It then measures, validates and compares the three.
The focus is on genuine parallel algorithms, correctness and honest performance measurement.
Every reported number comes from a real execution that has been validated against an independent reference, and no result is simulated or hard-coded.

## Workloads

| # | Workload | Sequential | OpenMP | CUDA (basic) | CUDA (optimized) |
|---|---|---|---|---|---|
| 1 | **Matrix multiplication** (float32) | cache-friendly i-p-j loops | parallel output rows | global-memory kernel | shared-memory tiled kernel |
| 2 | **Sum reduction** (float64) | left-to-right loop | `reduction(+)` | interleaved tree, repeated passes | grid-stride + warp shuffles, 2 stages |
| 3 | **Histogram** (int32, configurable bins and distributions) | single pass | thread-private histograms + parallel merge | global atomics | per-warp shared-memory sub-histograms |
| 4 | **Sorting** (int32) | `std::sort` | chunk sort + merge-path parallel merge | 1-bit LSD radix sort (hand-written scan) | 4-bit tiled LSD radix sort |
| 5 | **Monte Carlo π** | counter-based RNG, integer circle test | `reduction(+)` | grid-stride kernel, one atomic per block | (single CUDA version) |
| 6 | **Population fitness evaluation** (TierMind model; engine + experiment driver, not yet in the dashboard) | per-candidate loop | population- or item-parallel | S0: int32 genes, AoS, tree, two-stage | candidate tiling, SoA, uint8 genes, resident tables, shuffles, optional FP64 atomics |

For every workload and mode the project reports:
* timings: median, minimum and standard deviation;
* for the GPU, kernel-only time **and** end-to-end time including host↔device transfers;
* speedup, OpenMP parallel efficiency, throughput, and correctness status.

## Technologies

* **C++17** and **CUDA C++** (CUDA Toolkit 12.6, `sm_86`), **OpenMP**
* **CMake + Ninja**, built with MSVC 19.39 on Windows 11
* **Python 3** with `ctypes` bindings, **NumPy** and **pytest**
* **Streamlit**, **Plotly** and **pandas** for the interactive dashboard
* A stable C-compatible API (`core/include/pcl_api.h`) exported from one shared library, `pcl_core.dll`

## Quick start

```powershell
cmd /c scripts\build.cmd Release --clean
```

Build the native library and self-test (see section 3 for toolchain details).

```powershell
.\build\bin\pcl_selftest.exe
```

Run the native correctness tests and benchmarks.

```powershell
pip install -r requirements.txt
```

```powershell
python -m pytest tests -q
```

Run the Python test suite.

```powershell
python -m engine.runner --problem sorting --lengths 1000000,10000000 --distribution all --threads 8
```

Run an example benchmark sweep. `--problem` can be `matmul`, `reduction`, `histogram`, `sorting` or `monte_carlo`.

```powershell
python -m streamlit run dashboard/app.py
```

Launch the interactive dashboard **from the repository root**, then open http://localhost:8501 (see section 14).

## Project status

All five computational workloads are implemented, tested and benchmarked on an NVIDIA GeForce RTX 3050 Laptop GPU.
They can be run from the command line, from Python, or from the interactive multipage Streamlit dashboard.

Workload 6 (population fitness evaluation, modelled on TierMind) has all four execution modes in the native library, the Python bindings and the engine runner (`--problem popeval`), plus a resumable experiment driver (`python -m engine.popeval_experiments --smoke | --full | --group E1 ... E4`). It is not in the dashboard yet.
See [docs/workload6_spec.md](docs/workload6_spec.md).

The rest of this document describes the architecture, each algorithm, the benchmarking methodology and the measured results in detail.

---

## 1. Architecture

```
D:\PAGP
├── core\                         Native engine (C++17 / CUDA)  -> pcl_core.dll
│   ├── include\pcl_api.h         Public C-compatible API (the only boundary)
│   ├── common\                   Shared utilities (used by every problem)
│   │   ├── common.h              Internal declarations, CPU timing loop, GPU run-time struct
│   │   ├── cuda_utils.cuh        CUDA error mapping, RAII buffers/events, event-timed H2D/kernel/D2H loop
│   │   │                         (with time-based GPU warm-up)
│   │   ├── splitmix.h            SplitMix64 mixer, host + device (single definition)
│   │   ├── benchmark.cpp         Timing statistics (median/min/max/mean/stddev)
│   │   ├── validation.cpp        Reference comparison, compensated sum, reduction error bound
│   │   └── random.cpp            Deterministic counter-based inputs (float, double, int32 distributions)
│   ├── algorithms\matrix_multiplication\
│   │   ├── matrix.h              Internal module interface
│   │   ├── matrix_sequential.cpp Reference implementation
│   │   ├── matrix_openmp.cpp     OpenMP implementation
│   │   └── matrix_cuda.cu        CUDA global-memory + tiled kernels, device probe
│   ├── algorithms\reduction\
│   │   ├── reduction.h           Internal module interface
│   │   ├── reduction_sequential.cpp  Left-to-right double loop
│   │   ├── reduction_openmp.cpp      OpenMP reduction(+:sum)
│   │   └── reduction_cuda.cu         Basic (interleaved tree) + optimized (grid-stride/shuffle) kernels
│   ├── algorithms\histogram\
│   │   ├── histogram.h           Bin rule (host + device), internal module interface
│   │   ├── histogram_sequential.cpp  Single pass, 64-bit counters
│   │   ├── histogram_openmp.cpp      Thread-private histograms + parallel merge
│   │   └── histogram_cuda.cu         Global-atomic kernel + shared-memory sub-histogram kernel
│   ├── algorithms\sorting\
│   │   ├── sorting.h             Internal module interface
│   │   ├── sort_sequential.cpp   std::sort
│   │   ├── sort_openmp.cpp       Chunk sort + merge-path parallel merge rounds
│   │   └── sort_cuda.cu          Hand-written device scan + 1-bit and 4-bit LSD radix sorts
│   ├── algorithms\monte_carlo\
│   │   ├── monte_carlo.h         Sample generator + integer circle test (host + device)
│   │   ├── monte_carlo_sequential.cpp
│   │   ├── monte_carlo_openmp.cpp    reduction(+:inside)
│   │   └── monte_carlo_cuda.cu       Grid-stride kernel, shuffle reduction, one atomic per block
│   ├── algorithms\popeval\       Workload 6: generators, reference, derive, spec + memory,
│   │                             sequential, OpenMP, CUDA basic (S0) and optimized evaluators
│   ├── bindings\
│   │   ├── api_helpers.h         Shared helpers for the binding files
│   │   ├── pcl_api.cpp           extern "C": environment, inputs, matrix multiplication
│   │   ├── pcl_api_reduction.cpp extern "C": reduction
│   │   ├── pcl_api_histogram.cpp extern "C": histogram
│   │   ├── pcl_api_sorting.cpp   extern "C": sorting
│   │   ├── pcl_api_monte_carlo.cpp extern "C": Monte Carlo pi
│   │   ├── pcl_api_popeval.cpp   extern "C": population evaluation (Workload 6)
│   │   └── pcl_api_layout.cpp    extern "C": struct field layouts, build info
│   └── tools\                    pcl_selftest.exe (public API only), pcl_unittest.exe (internals)
│       ├── selftest_common.h     Options + pass/fail bookkeeping
│       ├── pcl_selftest.cpp      main() + matrix multiplication tests/benchmarks
│       ├── selftest_reduction.cpp  Reduction tests/benchmarks
│       ├── selftest_histogram.cpp  Histogram tests/benchmarks
│       ├── selftest_sorting.cpp    Sorting tests/benchmarks
│       ├── selftest_monte_carlo.cpp  Monte Carlo tests/benchmarks
│       ├── selftest_popeval.cpp  Workload 6 correctness checks
│       └── pcl_unittest.cpp      Checked math, quartiles, spec resolution, memory formulas
├── engine\                       Python orchestration layer
│   ├── native.py                 ctypes structs + safe wrappers around pcl_core.dll
│   ├── runner.py                 Experiment runner (inputs -> reference -> all modes) + CLI
│   ├── metrics.py                Speedup / efficiency / table formatting (all problems)
│   └── popeval.py                Workload 6 int64 oracle + aggregate comparator
├── tests\
│   ├── test_matmul_native.py     pytest: matrix multiplication (NumPy float64 reference)
│   ├── test_reduction_native.py  pytest: reduction (math.fsum reference, hidden-GPU test)
│   ├── test_histogram_native.py  pytest: histogram (NumPy edge/searchsorted reference, hidden-GPU test)
│   ├── test_sorting_native.py    pytest: sorting (np.sort + Counter references, hidden-GPU test)
│   ├── test_monte_carlo_native.py pytest: Monte Carlo (NumPy re-implementation of the generator)
│   ├── test_dashboard_helpers.py pytest: dashboard helpers + Streamlit AppTest of every page
│   ├── test_metrics_summarize.py pytest: failed runs excluded from speedups
│   ├── test_popeval_*.py         pytest: Workload 6 ABI, generators, reference, validation
│   └── data\abi_v5_layout.json   Golden v5 struct layouts
├── dashboard\                    Streamlit dashboard (section 14)
│   ├── app.py                    Entry point: theme, navigation, sidebar status
│   ├── pages\                    01_Overview … 06_About
│   └── ui\                       workload_config, execution, history, charts, analysis,
│                                 results, components, styling, engine_state
├── .streamlit\config.toml        Dashboard theme (dark) and privacy settings
├── scripts\build.cmd             Configure + build with the pinned MSVC toolset
├── results\                      Benchmark output (later phases)
├── CMakeLists.txt
└── requirements.txt
```

The layers:

| Layer | Where | Responsibility |
|---|---|---|
| Computational | `core\algorithms` | The algorithms only. No timing, no I/O. |
| Benchmark / validation | `core\common`, `core\bindings` | Timing loops, statistics, reference comparison, and error codes. |
| C API | `core\include\pcl_api.h` | Stable ABI: plain structs, fixed-width types, status codes, and messages. |
| Orchestration | `engine\` | Generates inputs, sequences modes, and computes derived metrics. |
| Presentation | `dashboard\` | *(later phase)* |

## 2. Requirements

These versions were verified on the development machine:

| Component | Version |
|---|---|
| OS | Windows 11 x64 |
| CPU | Intel Core i5-13450HX (6 P-cores + 4 E-cores, 16 hardware threads) |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 6 GB, compute capability 8.6 (sm_86), 20 SMs |
| NVIDIA driver | 566.07 |
| CUDA Toolkit | 12.6.85 |
| C++ compiler | MSVC 19.39.33523 (VS 2022 Build Tools, toolset 14.39.33519), x64 |
| CMake / Ninja | 3.31.6 / 1.12.1 (bundled with VS Build Tools) |
| Python | 3.13 with numpy and pytest (`pip install -r requirements.txt`) |

### Toolchain notes (important on this machine)

* **Two MSVC toolsets are installed (14.39 and 14.44).**
  Plain `vcvars64.bat` selects the newest one (14.44).
  `scripts\build.cmd` calls `vcvars64.bat -vcvars_ver=14.39`.
  `CMakeLists.txt` then **stops with an error** if the compiler is not 19.39.x, instead of silently building with a different compiler.
  To deliberately accept another MSVC version, configure with `-DPCL_EXPECTED_MSVC_VERSION=""`.
* **Generator: Ninja, not the Visual Studio generator.**
  The CUDA MSBuild integration (`CUDA 12.6.props/targets`) is not installed into VS Build Tools, so the `Visual Studio 17 2022` generator cannot compile `.cu` files.
  Ninja uses the compiler from the activated environment, and the script passes the exact 14.39 `cl.exe` as both the C++ compiler and the CUDA host compiler.
* The host-compiler path is passed with forward slashes. With backslashes, nvcc's `-ccbin` argument loses the separators.
* OpenMP and CUDA are both `REQUIRED` in CMake. A build without them fails; it never degrades silently.
* The CUDA runtime is linked statically, so `pcl_core.dll` only depends on the MSVC runtime and `vcomp140.dll` (the OpenMP runtime), both part of the VC++ Redistributable.

## 3. Build and run

From PowerShell, in `D:\PAGP`:

```powershell
cmd /c scripts\build.cmd Release --clean
```

This produces `build\bin\pcl_core.dll` and `build\bin\pcl_selftest.exe`.
Incremental rebuild: `cmd /c scripts\build.cmd`.

Self-test (correctness for all sizes and modes, then benchmarks):

```powershell
.\build\bin\pcl_selftest.exe
```

Options:
* `--only all|matmul|reduction|histogram|sorting|monte_carlo|popeval` (`popeval`: correctness checks only, no benchmarks yet)
* `--no-bench`
* `--bench-sizes 512,1024,2048` (matrix multiplication)
* `--reduce-sizes 1000,10000,100000,1000000,10000000` (reduction)
* `--hist-sizes 10000,100000,1000000,10000000`, `--hist-bins 256` (histogram; benchmarks run for all 4 distributions)
* `--sort-sizes 1000,10000,100000,1000000,10000000` (sorting; benchmarks run for all 6 datasets)
* `--mc-sizes 100000,1000000,10000000,100000000` (Monte Carlo π sample counts)
* `--reps 5`, `--threads 8`, `--seed 20251201`

Exit code: `0` means all passed, `1` means a test failed, `2` means CUDA unavailable (the CPU tests still ran).

Python tests and runner:

```powershell
python -m pytest tests -q
```

```powershell
python -m engine.runner --m 1024 --threads 8 --reps 5
```

```powershell
python -m engine.runner --problem reduction --lengths 1000,100000,1000000,10000000 --threads 8 --reps 10
```

Runner options for reduction: `--input random|zeros|ones|alternating`, `--modes sequential,openmp,cuda_basic,cuda_optimized`, `--seed`.

```powershell
python -m engine.runner --problem histogram --lengths 1000000,10000000 --bins 16,64,256,1024 --distribution all --threads 8 --reps 10
```

Runner options for histogram: `--distribution uniform|normal|skewed|concentrated|all` (or a comma list), `--bins` (comma list), `--range 0,1048575`, `--modes sequential,openmp,cuda_global_atomic,cuda_shared`.
The default `--lengths` for histogram is `10000,100000,1000000,10000000`.

```powershell
python -m engine.runner --problem sorting --lengths 1000000,10000000 --distribution all --threads 8 --reps 5 --warmup 1
```

Runner options for sorting: `--distribution uniform|sorted|reverse|nearly_sorted|duplicates|mixed_sign|all` (or a comma list), `--modes sequential,openmp,cuda_radix_basic,cuda_radix_optimized`.
The default `--lengths` is `1000,10000,100000,1000000,10000000`.
`--warmup N` (all problems) overrides the default warm-up of 1 CPU run and 2 GPU runs. On the GPU, any warm-up ≥ 1 also lasts at least 500 ms (see section 9). `--warmup 0` measures cold.

```powershell
python -m engine.runner --problem monte_carlo --samples 100000,1000000,10000000,100000000 --seed 20251201 --threads 8 --reps 10
```

Runner options for Monte Carlo: `--samples` (comma list), `--seed`, `--cuda-block` (threads per block, 0 = 256), `--cuda-grid` (blocks, 0 = SMs × 8), `--modes sequential,openmp,cuda`.

```powershell
python -m engine.runner --problem popeval --items 100000,1000000 --population 64,256 --reps 15
```

Runner options for population fitness evaluation:

* inputs: `--items` and `--population` (comma lists), `--table-kind realistic|exact`, `--population-kind`
* OpenMP: `--omp-strategy 1|2`, `--omp-schedule 1|2`
* mode 3 switches: `--tile`, `--layout`, `--gene-bytes`, `--tables`, `--block-reduce`, `--final-reduce`
* CUDA modes: `--cuda-block`, `--cuda-grid` (blocks, 0 = min(ceil(N / block), 4 × SMs))
* the experiment driver: `--experiment smoke | full | E1 … E4`, `--resume DIR`, `--dry-run`. See docs/workload6_spec.md section 8.

Python usage:

```python
from engine.runner import run_matmul_experiment, run_reduction_experiment
from engine.metrics import format_table

exp = run_matmul_experiment(1024, 1024, 1024, threads=8, repetitions=5)
print(format_table(exp.summary_rows()))

red = run_reduction_experiment(10_000_000, threads=8, repetitions=10)   # or x=my_float64_array
print(red.reference_sum)
print(format_table(red.summary_rows()))

from engine.native import Distribution
from engine.runner import run_histogram_experiment
h = run_histogram_experiment(10_000_000, 256, distribution=Distribution.SKEWED, threads=8,
                             repetitions=10, return_counts=True)   # or x=my_int32_array
print(h.reference[:8], h.reference_out_of_range)
print(format_table(h.summary_rows()))

from engine.native import SortDistribution
from engine.runner import run_sorting_experiment
srt = run_sorting_experiment(10_000_000, distribution=SortDistribution.NEARLY_SORTED, threads=8,
                             repetitions=5, return_output=True)   # or x=my_int32_array
print(format_table(srt.summary_rows()))

from engine.runner import run_monte_carlo_experiment
mc = run_monte_carlo_experiment(100_000_000, seed=7, threads=8, repetitions=5)
print(mc.reference_inside, mc.pi_estimate)
print(format_table(mc.summary_rows()))
```

## 4. Matrix multiplication implementations

`C (m×n) = A (m×k) · B (k×n)`, with `C[i][j] = Σ_p A[i][p]·B[p][j]`.
Matrices are dense, row-major, contiguous `float32`.

### Sequential (`matrix_sequential.cpp`)
The loops are ordered **i–p–j**.
The innermost loop walks one row of `B` and one row of `C` contiguously (unit stride), which is cache friendly and lets the compiler vectorise it.
The textbook i–j–p order instead jumps `n` floats through `B` on every step.
Each `C[i][j]` is still summed in increasing `p` order.
This version is the **trusted reference**, and it is itself checked against an independent double-precision implementation.

### OpenMP (`matrix_openmp.cpp`)
`#pragma omp parallel for schedule(static) num_threads(T)` over the **output rows**.
* Rows of `C` are disjoint between threads, so there are no data races and no atomics or locks.
* `A` and `B` are shared and read-only.
* Every row costs the same, so a static schedule balances the load with no scheduling overhead.
* Each row runs exactly the sequential kernel, so the result is **bit-identical** to sequential (the tests confirm this).
* The thread count actually used is read from `omp_get_num_threads()` inside the region, so it is measured rather than assumed.
* MSVC's `/openmp` implements OpenMP 2.0, which is enough for this algorithm.
* If the library were built without OpenMP, this mode returns `PCL_ERR_OPENMP_UNAVAILABLE`. It never runs serially while claiming to be parallel.

### CUDA global memory (`matmul_global_kernel`)
* Thread blocks are 16×16, and the grid is `ceil(n/16) × ceil(m/16)`.
* Each thread computes one `C[row][col]` by reading a full row of `A` and a full column of `B` from global memory.
* Threads outside the matrix exit early.
* This is simple, but every input element is re-read from global memory many times.

### CUDA tiled / shared memory (`matmul_tiled_kernel<16>`)
* Each 16×16 block computes a 16×16 tile of `C` and steps along `k` one tile at a time.
* At each step:
  1. Each thread loads one element of `A` and one of `B` into `__shared__` memory.
  2. `__syncthreads()`.
  3. 16 multiply-adds from shared memory.
  4. `__syncthreads()` again, before the tile is overwritten.
* Global memory traffic falls by about the tile width (16×).
* **Dimensions that are not multiples of 16**: out-of-range loads are written as 0, which adds nothing to the dot product, and out-of-range threads skip the store.
* Every CUDA call, launch (`cudaGetLastError`) and synchronisation is checked.
* Device buffers and events are RAII objects, so they are freed on every error path.
* The free device memory is checked before allocation, and over-sized workloads are refused with `PCL_ERR_OUT_OF_MEMORY`.

### CUDA availability
`pcl_cuda_probe` reports CUDA as available **only after** a verification kernel has run on the device and its output has been checked.
When CUDA is unavailable, the CUDA modes are reported as `CUDA_UNAVAILABLE` and no timings are produced.

## 5. Sum reduction (Phase 2)

### What it is and why it can be parallelised
A **reduction** combines n values into one with an associative operator. Here the operator is `+`, so it computes `S = x₀ + x₁ + … + xₙ₋₁` over a contiguous `float64` array.

The sequential loop `s += x[i]` looks inherently serial, because each step needs the previous `s`.
But because addition is associative, the sum can be **regrouped**: `(x₀+x₁) + (x₂+x₃) + …`.
Independent workers can each sum a part of the array, and the partial sums are then combined in a tree.
This turns n−1 dependent steps into about n/P parallel work per worker plus log₂P combining steps.
This pattern is the basis of every parallel sum, dot product, norm, min/max and histogram.

All four implementations accumulate in **double precision**, and every mode receives exactly the same array.

### Sequential (`reduction_sequential.cpp`)
A left-to-right loop with one `double` accumulator.
Under the default `/fp:precise` floating-point model, the compiler may not reorder the additions.
This is exactly the textbook serial algorithm, with a loop-carried dependency.

### OpenMP (`reduction_openmp.cpp`)
`#pragma omp parallel ... reduction(+:sum)` with `#pragma omp for schedule(static)`.
* Every thread gets a **private** copy of `sum` (initialised to 0) and adds its contiguous chunk into it. There is no shared write, so there are no races, atomics or false sharing.
* The runtime combines the per-thread partial sums once at the end.
* The thread count actually used is measured inside the region.

### CUDA basic (`reduce_basic_kernel`, mode `cuda_basic`)
* **One element per thread**, 256 threads per block.
* Each block loads its 256 elements into shared memory and runs a binary tree with **interleaved addressing**: `if (tid % (2*stride) == 0) s[tid] += s[tid+stride]`, with a `__syncthreads()` after each of the 8 levels.
* Each block writes one partial sum. The host **re-launches the same kernel** on the partial sums, alternating between two device buffers, until one value remains. That is `ceil(log₂₅₆ n)` launches, e.g. 3 for n = 10⁷.
* Tails that don't fill a block are padded with 0 (the identity), so any length works.
* This is the classic starting point, with deliberate weaknesses:
  * divergent, scattered active threads;
  * 8 barriers per block;
  * a huge grid of tiny blocks;
  * several launches with global-memory round trips.

### CUDA optimized (`reduce_optimized_kernel`, mode `cuda_optimized`)
This is a different strategy, not a re-labelled copy:
1. **Grid-stride accumulation in registers.** A *fixed* grid of SMs × 8 = 160 blocks of 256 threads sweeps the whole array. Each thread adds many elements into a register, and consecutive threads read consecutive addresses, so loads are coalesced.
2. **Warp-level tree with `__shfl_down_sync`.** The 32 lanes of a warp combine their values register-to-register, with no shared memory and no barriers.
3. **Block aggregation in shared memory.** The 8 warp leaders store their values in shared memory. After **one** `__syncthreads()`, warp 0 reduces those 8 values with shuffles again.
4. **Second stage.** The same kernel, launched with **one block**, reduces the ≤ 160 block partial sums on the GPU.

That is exactly **2 launches** for any n (1 if a single block suffices).
The partial sums never leave the device, and only the 8-byte result is copied back.

### Why the results may differ slightly
Floating-point addition is **not associative**: `(a+b)+c` and `a+(b+c)` can round differently.
The four modes group the additions differently (left-to-right; per-thread chunks; 256-wide trees; grid-stride plus warp trees), so they may legitimately differ in the last bits.
They are therefore **not** required to match bit-for-bit. The test case "repeated 0.1" shows this: the 4 modes give 4 different, all-valid results.

**Reference:** Neumaier compensated summation (an improved Kahan algorithm). In the Python tests it is cross-checked against `math.fsum` (exactly rounded), and in the self-test against exact closed-form or integer sums.

**Tolerance** (`reduction_error_bound`, `validation.cpp`):

```
|sum - reference| ≤ (γ(n−1) + 2u + n·u²) · Σ|xᵢ|,   γ(m) = m·u / (1 − m·u),   u = 2⁻⁵³
```

* `γ(n−1)·Σ|xᵢ|` is the worst-case error bound for summing n doubles in **any** order (Higham, *Accuracy and Stability of Numerical Algorithms*, ch. 4).
* `(2u + n·u²)·Σ|xᵢ|` covers the reference's own error.
* For n = 1 the tolerance is 0, because every method must return the single value exactly.

The bound is rigorous, but it grows with n (≈ 5.6e-3 for 10⁷ random values in [-1, 1)).
So the self-test adds a much stricter check where mathematics allows it.
The generator's values are multiples of 2⁻²³ with Σ|xᵢ| < 2³⁰, so **every** partial sum in any order is exactly representable.
For these inputs, all four modes must return the exact sum **bit-for-bit**, which catches even a single dropped element.
The same holds for the zeros, repeated-3.0 and integer test inputs.

### Interpreting reduction speedups
A sum does 1 addition per 8 bytes read. It is **memory-bandwidth bound**, not compute bound.
* **CPU:** OpenMP helps once the array is large enough to amortise the parallel-region start-up (5–20 µs measured, depending on thread count). For small n (≤ 10⁴) the parallel version is *slower* than sequential, which is a real and expected result.
* **GPU, kernel-only:** the optimized kernel reads at a much higher rate than the basic one (see GB/s).
* **GPU, end-to-end:** the input must first cross PCIe (pageable `cudaMemcpy`; 7–11 GB/s measured on this machine). For a single sum this takes far longer than the CPU needs to add the numbers, so **end-to-end GPU speedup stays below 1×** even when the kernel is faster.
  On a GPU, a reduction pays off when the data is already resident in device memory, e.g. as one step of a longer GPU pipeline.

## 6. Histogram (Phase 3)

### What it is
A histogram counts how many input values fall into each of B **bins** (value intervals).
It is the basis of image equalisation, data profiling, radix sort and many statistics.

Unlike a sum, its output is an array that many threads must **update concurrently**.
Two elements in the same bin produce a write conflict. This makes the histogram the classic example of **contention**: performance depends on the *data*, not only on n.

### Input, range and bin assignment
* Input: `int32` values. The value range `[min, max]` is **inclusive**, with `W = max − min + 1` possible values (default `[0, 1048575]`, i.e. W = 2²⁰).
* **Bin rule**, computed **exactly in integer arithmetic** and identical on CPU and GPU: `bin(x) = floor((x − min) · B / W)`.
  * `x = min` goes to bin 0, and `x = max` goes to bin B−1, so the upper boundary is included.
  * Bin b holds the integers `x − min ∈ [⌈b·W/B⌉, ⌈(b+1)·W/B⌉ − 1]`. When W is not divisible by B, bin widths differ by at most 1.
  * There is a 32-bit fast path when `(W−1)·B < 2³²`, and an exact 64-bit path otherwise (e.g. the full int32 range, W = 2³²).
* Values outside `[min, max]` go into **no** bin. They are counted separately as `out_of_range`, so `sum(bins) + out_of_range == n` always holds and no index can go out of bounds.
* Constraints: `1 ≤ B ≤ min(W, 65536)`, `min ≤ max`, `1 ≤ n ≤ 2³¹ − 1`.

### Input distributions (`pcl_hist_generate`, counter-based and reproducible)
| Distribution | Definition | Fullest of 256 bins |
|---|---|---|
| `uniform` | every value equally likely | ≈ 0.4% |
| `normal` | Irwin–Hall (sum of 12 uniforms): bell curve centred in the range, sd = W/12, never clipped | ≈ 1.9% |
| `skewed` | `min + floor(W·u³)`: piled up at the low end | ≈ 16% |
| `concentrated` | 95% exactly one value (`min + W/3`), 5% uniform | ≈ 95% |

### Sequential (`histogram_sequential.cpp`)
One pass: compute the bin, then `++hist[b]` with **64-bit** counters. This is the reference for the other modes.

### OpenMP: thread-private histograms (`histogram_openmp.cpp`)
1. **Count.** Every thread owns a *private* histogram and processes a static chunk of the input, updating only its own counters. There are no atomics or locks, so there is **no contention for any distribution**. Each private histogram is padded to a multiple of 64 bytes so that two threads never share a cache line (no false sharing).
2. **Merge.** After the barrier, the bins are split between the threads, and each thread sums one bin across all private histograms. Every output counter has exactly one writer.

The extra cost is `T × B` counters and an `O(T·B)` merge, negligible compared with n here.
A single shared histogram with `#pragma omp atomic` is deliberately **not** used.

### CUDA global atomics (`hist_global_atomic_kernel`, mode `cuda_global_atomic`)
One thread per element computes the bin and does `atomicAdd(&counters[bin], 1)` directly in global memory.
* The counters are reset with `cudaMemsetAsync` at the start of every run (included in the kernel time).
* The result is copied back with a blocking `cudaMemcpy`, which waits for all atomics to finish.
* Atomics to the **same address** are serialised in the L2 cache. With few bins or concentrated data, thousands of threads queue on the same counters.

### CUDA shared-memory sub-histograms (`hist_shared_kernel`, mode `cuda_shared`)
This is a different strategy, not a re-labelled copy:
1. A **fixed grid** (SMs × 4 = 80 blocks of 256 threads) sweeps the input with a grid-stride loop.
2. Each block keeps **R private sub-histograms in shared memory**, and warp w updates replica `w mod R`.
   * With R = 8 (B ≤ 1024), every warp has its own copy, so a hot bin is contended only *inside one warp* instead of across the whole GPU.
   * The updates are on-chip shared-memory atomics.
3. After one `__syncthreads()`, the block sums its replicas bin by bin and does one global `atomicAdd` per **non-zero** bin. Global atomics drop from n to at most `grid × B`.
4. **Large B.** One window holds ≤ 8192 counters (32 KiB). R = min(8, 8192/B), i.e. 8 for B ≤ 1024, 4 for 2048, 2 for 4096 and 1 for 8192.
   For B > 8192, the bins are processed in **windows** of 8192, one launch (one pass over the input) per window, e.g. 8 passes for B = 65536.
   It is always the shared-memory algorithm and is never replaced by the global-atomic kernel.

Counters on the GPU are 32-bit. This is safe because n < 2³¹, so no counter can overflow. They are widened to 64-bit on the host after the copy-back (outside the timed region).

### Why skewed data causes contention
An atomic update is cheap when threads hit *different* addresses and serialised when they hit the *same* one.
* With uniform data and many bins, collisions are rare.
* With 16 bins, or skewed or concentrated data, most updates in flight target a handful of counters, and the hardware processes them one at a time.

The global-atomic kernel feels this directly. The shared-memory kernel absorbs it, because the hot counter is replicated per warp in fast on-chip memory and merged only once per block.
The CPU private-histogram scheme has no contention at all.

### Correctness
Histogram counts are integers, so **every bin must match exactly**: no tolerance. Each benchmark checks:
* every bin against the reference (the sequential histogram, or a caller-supplied one);
* the out-of-range count;
* the conservation law `sum(bins) + out_of_range == n`.

The tests use an **independent** reference that does not use the division formula: exact integer bin edges `min + ⌈b·W/B⌉`, with each value placed by binary search (`std::upper_bound` in C++, `np.searchsorted` in Python).

They cover:
* all 4 distributions × bins {16, 64, 256, 1024} × several sizes up to 10⁷;
* values exactly on, just below and just above every bin edge;
* the min and max of the range, negative ranges, the full int32 range (64-bit path) and B = W;
* empty bins, out-of-range values;
* B = 2048 to 65536 (replicas and windows);
* OpenMP thread counts from 1 to 16;
* invalid arguments, and a corrupted reference (must be detected).

## 7. Sorting (Phase 4)

All modes sort signed 32-bit integers into ascending order.
They handle negatives, zero, duplicates, `INT32_MIN`/`INT32_MAX`, any length from 0 to 2³¹−1, and leave the input array unchanged.
`n = 0` is valid: an empty array is already sorted, so nothing is executed or timed.

### Datasets (`pcl_sort_generate`, deterministic per seed)
| Dataset | Definition |
|---|---|
| `uniform` | uniform over the full int32 range |
| `sorted` / `reverse` | the uniform values in ascending / descending order |
| `nearly_sorted` | sorted, then `max(1, n/100)` random position swaps |
| `duplicates` | only 16 distinct values, including `INT32_MIN`, 0 and `INT32_MAX` |
| `mixed_sign` | uniform in [−1 000 000, 1 000 000] |

### Sequential (`sort_sequential.cpp`)
`std::sort` (MSVC introsort, O(n log n)) applied directly to `int32`. This is the baseline for speedups.

### OpenMP: chunk sort + parallel merge rounds (`sort_openmp.cpp`)
1. **Chunk.** Split the array into `C = min(T, n)` chunks with boundaries `c·n/C`, so sizes differ by at most one element. This also covers n < T. Each thread `std::sort`s one chunk, with no synchronisation.
2. **Merge.** Merge runs pairwise in `⌈log₂ C⌉` rounds, ping-ponging between the array and a workspace of n elements (allocated before timing). An odd run is copied through.
   A naïve "one thread per pairwise merge" would leave threads idle: the last round merges just two runs and would be serial.
   Instead, every pairwise merge is cut into equal-sized **output parts** with a **merge-path (co-rank) binary search**: for output position k it finds how many of the first k merged elements come from run A.
   All parts of a round form one `omp for`, so every round uses all T threads.
   The only synchronisation is the barrier at the end of each round.
   On ties, elements are taken from A first, so no element is lost or duplicated.
3. **Copy back.** If the result ended in the workspace, it is copied back in parallel.

`std::sort` on the whole array is never used for this mode.

### How signed radix sorting works
Radix sort orders **unsigned bit patterns**. In two's complement, negative numbers have the top bit set, so they would sort *after* positives.
Flipping the sign bit (`key ^ 0x80000000`) maps int32 order exactly onto uint32 order:
`INT32_MIN → 0x00000000`, `−1 → 0x7FFFFFFF`, `0 → 0x80000000`, `INT32_MAX → 0xFFFFFFFF`.
Both CUDA sorts flip the bit with a kernel before the first pass and flip it back after the last pass.

LSD (least-significant digit first) radix sort processes the digits from low to high.
It is correct only if every pass is **stable**, i.e. equal digits keep the order produced by earlier passes. Both kernels below are stable by construction.

Both share a **hand-written device-wide exclusive scan** (no CUB or Thrust):
* each 256-thread block scans a 1024-element tile in shared memory (4 items per thread, warp shuffles);
* the tile totals are scanned recursively (10⁷ → 9 766 → 10 → 1);
* a second kernel adds each tile's offset to its elements.

### CUDA radix sort, basic (`cuda_radix_basic`): 1 bit × 32 passes
Each pass is the textbook **split** primitive:
1. `flags[i] = (bit b of key i == 0)`.
2. Exclusive-scan the flags: `pos0[i]` = number of zero-bit keys before i.
3. Scatter: a zero-bit key goes to `pos0[i]`; a one-bit key goes to `zeros_total + (i − pos0[i])`.

That is 32 passes and 162–226 kernel launches. Every pass streams the keys, the flags and every scan level through global memory.

### CUDA radix sort, optimized (`cuda_radix_optimized`): 4 bits × 8 passes
This is a different algorithm (in the style of Satish et al.), not a re-labelled copy. Per pass:
1. **Tile histograms.** Each 1024-key tile counts its 16 digit values. The counts are stored **digit-major** (`table[d·tiles + t]`).
2. **Scan** the 16 × n/1024 table. The result is the global start of digit d in tile t: all smaller digits first, then earlier tiles. This ordering is what makes the pass stable.
3. **Tile scatter.**
   * The tile is loaded into shared memory and **sorted by its 4-bit digit on-chip**, using four stable 1-bit splits with block scans.
   * Keys with equal digits are then contiguous, so consecutive threads write consecutive global addresses (coalesced): `table[d][t] + rank within the tile's digit group`.
   * The partial last tile is padded with `0xFFFFFFFF`, which sorts after every real key, and the padding is never written out.

The result is 4× fewer passes, a scan over 16·n/1024 counters instead of n flags, and 42 launches for 10⁷ keys.

### Correctness
Every benchmark checks three things exactly:
1. the output equals the reference element by element;
2. the output is non-decreasing;
3. the output is a **permutation of the input**, using an order-independent multiset fingerprint (two salted 64-bit hash sums) that does not depend on the reference.

The tests use **independent references**:
* a CPU 8-bit LSD counting-radix sort in the self-test (a different algorithm from `std::sort` and from both GPU kernels);
* `np.sort` and exact `collections.Counter` multisets in pytest.

They also check that the input is unchanged.

Coverage:
* 6 datasets × sizes 1, 2, 3, 7, 255, 1000, 1023, 1024, 1025, 4097, 10 007, 10⁵, 10⁶, 10⁷ (odd, non-power-of-two and tile boundaries);
* `INT32_MIN`/`INT32_MAX`, all-equal arrays, alternating extremes and negative-only arrays;
* n = 0, n < threads, and 1–16 OpenMP threads;
* in-place `pcl_sort_compute`;
* a wrong reference (must be detected), invalid pointers, sizes, modes, distributions and configurations, `out` aliasing `in` in a benchmark;
* hidden GPU: the CUDA modes report `CUDA_UNAVAILABLE`, with no CPU fallback.

## 8. Monte Carlo π estimation (Phase 5)

### The method
Draw N points uniformly in the unit square. The fraction that falls inside the quarter disc `x² + y² ≤ 1` tends to its area, π/4, so `π ≈ 4 · inside / N`.
Every sample is **independent** of every other, which makes this an *embarrassingly parallel* problem.
The only communication is the final sum of the hit counts.

### Counter-based deterministic random numbers + integer coordinates
A classic stateful generator (`rand()`, Mersenne Twister) is a shared, sequential state, which can't be split between threads reproducibly.
Instead, every random number is a **pure function of (seed, sample index, coordinate stream)** (SplitMix64, `core/common/splitmix.h`):

```
s0 = splitmix64(seed)                    computed once on the host
x  = splitmix64(s0 ^ (2·i))     >> 33    top 31 bits: x ∈ [0, 2^31)
y  = splitmix64(s0 ^ (2·i + 1)) >> 33    top 31 bits: y ∈ [0, 2^31)
inside(i)  ⇔  x·x + y·y ≤ 2^62           exact 64-bit unsigned arithmetic
```

* **Integer coordinates.** The coordinates are integers on a 2³¹ × 2³¹ grid, and the test is an exact integer comparison against R² = (2³¹)² = 2⁶².
  `x·x + y·y < 2⁶³`, so nothing overflows, and no floating-point conversion is involved anywhere.
  The discretisation bias is of order 2⁻³¹, far below the statistical error.
* **Identical on CPU and GPU.** The generator and the test (`mc_sample_inside`) are one `__host__ __device__` function, using only 64-bit XOR, shift and multiply.
  CPU and GPU therefore evaluate **exactly the same samples**.
  The count does not depend on the number of threads, the schedule, the CUDA block order or the launch configuration.
* **No stored samples.** Nothing is allocated per sample and nothing is transferred to the GPU; each sample is regenerated where it is needed.

### Implementations
* **Sequential** (`monte_carlo_sequential.cpp`): one loop over i, with a 64-bit hit counter.
* **OpenMP** (`monte_carlo_openmp.cpp`): `#pragma omp parallel for reduction(+:inside) schedule(static)`.
  Every thread has a private 64-bit counter (no shared counter, no atomics, no contention).
  The static schedule gives contiguous index ranges whose sizes differ by at most one iteration, so uneven n is handled.
* **CUDA** (`monte_carlo_cuda.cu`, mode `cuda` = mode 2):
  * a fixed grid (default SMs × 8 = 160 blocks of 256 threads) with a **grid-stride loop**, so each thread processes about n/40 960 samples, generated **on the GPU** from their index;
  * per-thread 64-bit counters reduced with **warp shuffles** and one shared-memory round per block;
  * **one 64-bit `atomicAdd` per block**, i.e. 160 global atomics in total, independent of n;
  * only the 8-byte count is copied back.

  Block size (multiples of 32 up to 1024) and grid size are configurable. The tests confirm that 6 block sizes × 5 grid sizes all give the same count.
  Monte Carlo has a **single** CUDA implementation; mode 3 is rejected with `INVALID_ARGUMENT`.

### Correctness
All three modes must return **exactly the same `inside` count**: integers, so no tolerance.

The references are independent of the library:
* a separate C++ re-implementation of the documented generator in the self-test;
* a **pure NumPy** re-implementation (uint64 wrap-around arithmetic) in pytest;
* `pcl_mc_sample` exposes the generator so that individual coordinates can be checked against both.

Coverage:
* n = 1, 2, 3, 7, 31, 32, 33, 255–257, 1000, 1023, 4097, 100 003, 10⁶, 10 000 019, 2·10⁷ and 10⁸, with several seeds;
* repeatability, and different seeds giving different counts;
* OpenMP with 1–16 threads, and CUDA block × grid combinations;
* `0 ≤ inside ≤ n`, and a finite, non-negative estimate;
* invalid spec, counts, block and grid sizes, modes and configs, and a wrong reference;
* hidden GPU: `CUDA_UNAVAILABLE`, no fallback.

### Statistical error vs performance
The estimate's accuracy is a property of **N and the seed**, not of the implementation.
All modes evaluate the same samples, so they return the *same* estimate and the *same* error. A faster mode is not more accurate; it reaches a given N sooner.
The results report:
* `|π_est − π|`, the actual error for this seed;
* the theoretical standard error `SE = 4·√(p(1−p)/N)`, p = π/4 (≈ 1.64·10⁻⁴ at N = 10⁸).

The error shrinks like 1/√N: 100× more samples give only 10× more accuracy.
The measured `|err|/SE` ratios (0.66–0.92) are consistent with a fair generator.

## 9. Benchmarking methodology

| Quantity | How it is measured |
|---|---|
| CPU time | `std::chrono::steady_clock` around the multiplication only. Inputs are generated and output buffers allocated **before** timing. |
| GPU kernel time | `cudaEventRecord` before and after the kernel launch(es), then `cudaEventElapsedTime`. For reduction this covers **all** launches of one execution. |
| GPU H2D / D2H | CUDA events around `cudaMemcpy` of the inputs (A+B, or the array) and of the output (C, or the 8-byte sum). Pageable host memory is used, as Python/NumPy provides it. |
| GPU end-to-end | One event pair around **H2D + kernel + D2H**. |
| GPU setup | `cudaMalloc` time, reported separately as `setup_ms`. **Not** included in any algorithm time. |
| Sorting (CPU) | The sort is in place, so before **every** run the unsorted input is copied into the work buffer **untimed** (`time_cpu_runs_with_setup`). The OpenMP merge workspace is allocated once, before timing. |
| CUDA context creation | Forced by `cudaFree(0)` before timing. Excluded. |
| Warm-up | CPU: 1 untimed run (self-test default). GPU: 2 untimed full runs **and at least 500 ms of untimed GPU work** (added in Phase 5, see below). Configurable; `warmup = 0` measures cold. |
| Monte Carlo (GPU) | No input upload exists (H2D is reported as absent, not as 0 ms). Kernel time covers resetting the counter plus the kernel; D2H is the 8-byte count. |
| Repetitions | Configurable. The **median** is the headline value; min, max, mean and sample standard deviation are also reported. |
| Python overhead | None. Timing happens inside C++, and Python only calls once per benchmark. |

Inputs are generated by a **counter-based generator** (SplitMix64 of `seed` and the element index).
The same seed always produces bit-identical inputs, and every mode receives exactly the same inputs.
`pcl_fill_uniform_f64` (reduction) produces exactly the same values as `pcl_fill_uniform` (matrices), stored as double.

The CPU timing loop (`time_cpu_runs`) and the GPU event-timing loop (`cuda_timed_runs`) are shared helpers, so every problem is measured the same way.
Each GPU run synchronises on the final event, so the result has been copied back to the host **before** it is validated.

### GPU clock ramp-up and the time-based warm-up (found in Phase 5)
The RTX 3050 Laptop idles in a low-clock P-state (P5/P8, ≈ 200–800 MHz) and needs roughly **300–500 ms of continuous load** to reach its boost clock (P0, ≈ 2030 MHz).
A warm-up of a fixed number of short runs therefore measured an intermediate clock.

Measured for 10⁸ Monte Carlo samples after a 3 s idle gap:

| Warm-up runs | Median kernel time |
|---|---|
| 0 | 17.1 ms |
| 2 | 9.0 ms |
| 20 | 2.9 ms |
| 200 | 1.71 ms |

`nvidia-smi` read P0 at 2032 MHz during sustained runs.

Since Phase 5, the shared `cuda_timed_runs` keeps warming up until both the requested runs **and** 500 ms of wall time are done. The same configuration is then stable: 1.722 ms in two separate trials.
This changed **only when timing starts**, not any algorithm or result.
* **Compute-bound kernels were under-reported before** (matmul tiled at 1024³: 4.23 → 2.64 ms; Monte Carlo at 10⁸: 4.3 → 1.72 ms).
* **Memory-bound kernels barely changed** (histogram 0.29 → 0.30 ms, radix sort 7.31 → 7.31 ms, optimized reduction 0.55 → 0.53 ms).

The Phase 1–4 tables in section 11 are kept as originally measured. Section 11 also lists re-measured values.

### Validation (matrix multiplication; reduction: see section 5; histogram: section 6; sorting: section 7; Monte Carlo: section 8)
An element passes if `|x − ref| ≤ abs_tol + rel_tol·|ref|`, with defaults `rel_tol = 1e-4` and `abs_tol = 1e-4·√k`.

The tolerance is needed because GPUs fuse multiply and add into one FMA instruction (one rounding instead of two).
The result is still correct, but it differs from the CPU in the last bits, and the error grows with the dot-product length `k`.
The observed GPU differences are around 1e-5. A real bug (wrong index, race, missing tile) produces errors of order 0.1–1, which the tolerance catches.
The negative tests confirm the validator detects a single corrupted element.

## 10. Interpreting the metrics

All metrics use **median** times in milliseconds.

* **Speedup** `S = T_seq / T_mode`.
* **CPU parallel efficiency** `E = S / P`, where `P` is the number of OpenMP threads actually used.
* **GPU speedup** uses **end-to-end** GPU time by default, so it is a fair comparison with CPU times, which include all the work.
  The kernel-only speedup is shown separately and labelled as such.
* **GPU efficiency is deliberately not reported.** CUDA cores are not independent processors comparable to CPU threads, and any choice of `P` would be invented.
* **GFLOPS** = `2·m·n·k / T_compute`. For CUDA this uses kernel time, so it is the kernel's throughput.
* **GB/s** (reduction) = `n · 8 bytes / T_compute`: the rate at which the input array is read.
* **Melem/s** (histogram) = `n / T_compute`: million input elements binned per second.
  For CUDA this is the kernel rate. End-to-end it is limited by the upload of `4·n` bytes over PCIe.
* **Max bin share** (histogram) = fraction of the input in the fullest bin, a direct measure of how much contention the data creates.
* **Mkeys/s** (sorting; shown as `Melem/s` by the runner) = `n / T_compute`.
* **Msamples/s** (Monte Carlo; shown as `Melem/s` by the runner) = `N / T_compute`.
  π estimate, |error| and SE are **statistical** quantities, identical for every mode.

## 11. Measured results

**Power state matters a lot on this laptop.** On battery, Windows and the NVIDIA driver cap the GPU clocks.
During the Phase 2 runs, `nvidia-smi` reported performance state P5 at 457 MHz SM clock (max 2100 MHz), with power-cap and thermal clock throttling active.
The Phase 3 runs below were made on AC power, with the GPU at P0 / ≈2030 MHz.
Benchmark on AC power, and check `nvidia-smi` before quoting numbers.

The first GPU benchmark after the GPU has been idle can also be slow while clocks ramp up.
In the Phase 3 self-test, the very first histogram table (uniform) showed about 10× slower shared-kernel times than an identical re-run a few minutes later.
For quoted numbers, use the runner sweeps below, or run each configuration twice.
The same effect appeared in Phase 4: the first sort configuration of each process (uniform, 10⁶) ran 1.3–2.3× slower on the GPU than its neighbours.

Back-to-back runs of the same GPU configuration also vary. In the Phase 4 runner sweep, some 10⁷ sorts took 10–40% longer than in the self-test a few minutes earlier (e.g. optimized reverse: 10.46 vs 7.31 ms).
Treat differences below about 20% between separate runs as noise.

Most of these GPU warm-up and variance effects were explained in Phase 5 by GPU clock ramp-up (section 9) and are fixed by the time-based warm-up.
**GPU numbers in the Phase 1–4 tables below were measured before that fix.** For compute-bound kernels they understate the GPU (see "Regression re-measurement" below).

The **CPU baseline also varies**. Single-core turbo is limited by power and temperature, so a long sequential run, or one following minutes of load, runs slower.
For example, sequential Monte Carlo at 10⁷ ran at 713 Msamples/s in the runner but at 293 Msamples/s at the end of the full self-test.
This changes the "speedup" and "efficiency" figures. Compare modes measured in the same run.

### Matrix multiplication (Phase 1, AC power)

These were measured on 2026-12-01, using `pcl_selftest.exe` with its defaults: 16 OpenMP threads, 5 repetitions, median.

| Size (n³) | Sequential | OpenMP (16 thr) | CUDA global kernel / e2e | CUDA tiled kernel / e2e | OpenMP S / E | Tiled e2e S |
|---|---|---|---|---|---|---|
| 512 | 12.66 ms | 1.88 ms | 0.73 / 1.25 ms | 0.57 / 1.08 ms | 6.7× / 42% | 11.7× |
| 1024 | 99.73 ms | 15.26 ms | 5.54 / 7.00 ms | 4.23 / 5.70 ms | 6.5× / 41% | 17.5× |
| 2048 | 1608.5 ms | 172.0 ms | 46.06 / 51.53 ms | 33.70 / 39.30 ms | 9.4× / 59% | 40.9× |

What these show:
* **Tiling helps.** The tiled kernel is about 1.3× faster than the global-memory kernel (≈510 vs ≈385 GFLOPS).
* **Transfers matter at small sizes.** At 512³, transfers are about half of the GPU's end-to-end time. At 2048³ they are about 15%, which is why the GPU's advantage grows with problem size.
* **16 threads ≠ 16× speedup.** The CPU has 6 P-cores with Hyper-Threading plus 4 slower E-cores. Hyper-Threaded siblings share execution units, and the loop is memory-bandwidth bound.
* **Super-linear-looking jump at 2048³.** The sequential code falls from ~21 to ~11 GFLOPS at 2048³ because `B` (16 MB) no longer fits in cache. The parallel version keeps more of the working set in the combined per-core caches.

### Sum reduction (Phase 2, AC power, re-measured during Phase 3)

`python -m engine.runner --problem reduction --lengths 1000000,10000000 --threads 8 --reps 10` (median, ms):

| n | Sequential | OpenMP (8 thr) | OpenMP S / E | CUDA basic kernel / e2e | CUDA optimized kernel / e2e | Opt. kernel GB/s | Opt. kernel S / e2e S |
|---|---|---|---|---|---|---|---|
| 10⁶ | 0.4556 | 0.1212 | 3.8× / 47% | 0.2331 / 0.9703 | 0.0923 / 0.8339 | 86.7 | 4.9× / 0.55× |
| 10⁷ | 5.5891 | 1.4599 | 3.8× / 48% | 1.9964 / 9.0192 | 0.5528 / 7.6181 | 144.7 | 10.1× / 0.73× |

On AC power the optimized kernel reads at 145 GB/s, about 75% of the RTX 3050 Laptop's nominal 192 GB/s, and is 3.6× faster than the basic kernel.
End-to-end it still loses to the CPU, because the 80 MB upload takes ≈ 7 ms.

### Sum reduction (Phase 2, ON BATTERY, GPU clocks throttled)

These were measured on 2026-12-01 with `python -m engine.runner --problem reduction --lengths 1000,100000,1000000,10000000 --threads 8 --reps 10` (median, ms).
The **GPU was throttled** (see above), so the GPU columns understate what the RTX 3050 can do. Re-run on AC power for representative numbers.

| n | Sequential | OpenMP (8 thr) | OpenMP S / E | CUDA basic kernel / e2e | CUDA optimized kernel / e2e | Opt. kernel GB/s | Opt. kernel S / e2e S |
|---|---|---|---|---|---|---|---|
| 10³ | 0.0005 | 0.0053 | 0.09× / 1.2% | 0.0236 / 0.0696 | 0.0225 / 0.0863 | 0.4 | 0.02× / 0.01× |
| 10⁵ | 0.0467 | 0.0138 | 3.4× / 42% | 0.3125 / 0.5114 | 0.0774 / 0.2062 | 10.3 | 0.60× / 0.23× |
| 10⁶ | 0.4571 | 0.0604 | 7.6× / 95% | 0.7995 / 1.6248 | 0.4080 / 1.1686 | 19.6 | 1.12× / 0.39× |
| 10⁷ | 5.7027 | 1.2749 | 4.5× / 56% | 5.2087 / 13.2207 | 1.3109 / 8.4293 | 61.0 | 4.35× / 0.68× |

What these show (even throttled):
* **The optimized kernel is about 4× faster than the basic kernel** at 10⁷ (1.31 vs 5.21 ms, 61 vs 15 GB/s): fewer launches, no divergence, one barrier per block, and register accumulation.
* **The PCIe transfer dominates the GPU's end-to-end time.** At 10⁷, the 80 MB upload takes ≈ 7 ms (≈ 11 GB/s), more than the whole sequential sum, so end-to-end GPU speedup stays below 1×.
* **OpenMP efficiency peaks at mid sizes** (95% at 10⁶ with 8 threads, where the 8 MB array fits in cache), then drops at 10⁷ as the array streams from DRAM and memory bandwidth becomes the limit.
* **At small n, overhead wins.** Parallel-region start-up and kernel launch latency (≈ 5–25 µs) exceed the 0.5 µs a single core needs for 1000 additions.

### Histogram (Phase 3, AC power)

`python -m engine.runner --problem histogram --lengths 10000000 --bins 16,64,256,1024 --distribution all --threads 8 --reps 10`
gives n = 10⁷ int32 values in the range [0, 1048575]. Times are medians in ms; "kern" is kernel-only, "e2e" includes H2D (≈ 3.5 ms for 40 MB) and D2H.

| Distribution | Bins | Max bin share | Sequential | OpenMP (8 thr) S / E | Global atomic kern / e2e | Shared kern / e2e | Shared Melem/s |
|---|---|---|---|---|---|---|---|
| uniform | 16 | 6.3% | 13.92 | 2.2× / 28% | 3.44 / 7.17 | 0.358 / 4.00 | 27,932 |
| uniform | 256 | 0.4% | 16.26 | 4.6× / 58% | 3.06 / 7.53 | 0.295 / 3.96 | 33,920 |
| uniform | 1024 | 0.1% | 15.04 | 4.3× / 54% | 1.01 / 5.28 | 0.474 / 4.53 | 21,090 |
| normal | 16 | 27.1% | 14.27 | 4.2× / 53% | 4.35 / 8.01 | 0.283 / 3.81 | 35,325 |
| normal | 256 | 1.9% | 14.34 | 4.1× / 52% | 1.80 / 5.64 | 0.285 / 3.85 | 35,051 |
| skewed | 16 | 39.7% | 14.83 | 2.6× / 33% | 3.26 / 7.06 | 0.284 / 3.82 | 35,235 |
| skewed | 256 | 15.7% | 15.04 | 4.2× / 53% | 3.29 / 7.05 | 0.291 / 3.85 | 34,378 |
| concentrated | 16 | 95.3% | 14.62 | 4.0× / 50% | 5.39 / 9.02 | 0.283 / 3.86 | 35,341 |
| concentrated | 256 | 95.0% | 13.95 | 4.0× / 51% | 5.32 / 8.88 | 0.285 / 3.79 | 35,124 |
| concentrated | 1024 | 95.0% | 14.50 | 4.2× / 52% | 5.20 / 8.80 | 0.457 / 4.08 | 21,889 |

What these show:
* **Contention is real and data-dependent for global atomics.** Uniform data in 1024 bins: 1.0 ms. Concentrated data (95% in one bin): 5.2–5.4 ms, whatever the bin count, more than 5× slower, purely from serialised atomics on one address.
* **Shared-memory sub-histograms remove the data dependence.** About 0.28–0.29 ms for every distribution up to 256 bins (≈ 35 Gelem/s). That is 6–10× faster than the global-atomic kernel on low-contention data and ≈ 19× faster on concentrated data, because the per-warp replicas absorb the hot bin.
* **Large histograms cost occupancy.** At 1024 bins, the shared kernel needs 32 KiB per block (8 replicas × 1024 counters), so only 3 of the 4 blocks fit per SM, and it slows to ≈ 0.46 ms.
  Sizing the grid to one full wave of resident blocks was tried and gave **no** improvement. The cost is the lower number of resident warps (less latency hiding), not wave quantisation.
* **End-to-end, the GPU wins only modestly** (≈ 3.5–4×). The 40 MB upload (≈ 3.5 ms at ≈ 11 GB/s) is more than 10× the shared kernel time.
* **OpenMP reaches ≈ 4× with 8 threads (≈ 50% efficiency).** The binning loop runs at ≈ 700 Melem/s per core and the threads share memory bandwidth. Some 16-bin runs were slower (2.2–2.6×); with only 16 counters, consecutive increments of the same counter form dependency chains, and the results varied between runs.

The self-test (`pcl_selftest.exe`, 16 threads, 5 repetitions, bins = 256) also reports all four distributions at n = 10⁴…10⁷.
For small n (10⁴) every parallel version is limited by fixed overheads (≈ 15–20 µs per parallel region or kernel launch). OpenMP gains at most 1.3× over the 23 µs sequential loop, and both GPU versions are 3–4× *slower* end-to-end.

### Sorting (Phase 4, AC power)

Measured with `pcl_selftest.exe` (16 OpenMP threads, 5 repetitions, median, ms). The GPU was at P0 / ≈2030 MHz with no throttle reasons reported.
n = 10⁷ int32 keys:

| Dataset | Sequential | OpenMP (16 thr) S / E | Radix basic kern / e2e | Radix optimized kern / e2e | Optimized e2e S | Optimized Mkeys/s |
|---|---|---|---|---|---|---|
| uniform | 965.3 | 81.4 — 11.9× / 74% | 73.66 / 86.90 | 7.33 / 20.38 | **47.4×** | 1 364 |
| sorted | 160.4 | 15.7 — 10.2× / 64% | 73.79 / 86.44 | 7.31 / 20.51 | 7.8× | 1 368 |
| reverse | 164.2 | 17.6 — 9.3× / 58% | 73.67 / 84.59 | 7.31 / 18.97 | 8.7× | 1 368 |
| nearly_sorted | 189.3 | 29.2 — 6.5× / 41% | 73.66 / 86.78 | 7.35 / 17.35 | 10.9× | 1 360 |
| duplicates | 148.7 | 20.6 — 7.2× / 45% | 73.62 / 86.55 | 7.28 / 23.75 | 6.3× | 1 373 |
| mixed_sign | 919.7 | 74.1 — 12.4× / 78% | 73.62 / 86.86 | 7.30 / 20.28 | **45.3×** | 1 371 |

Small inputs (uniform; ms, end-to-end):

| n | Sequential | OpenMP (16 thr) | Radix basic | Radix optimized |
|---|---|---|---|---|
| 10³ | 0.018 | 0.051 | 0.815 | 0.251 |
| 10⁴ | 0.473 | 0.072 | 1.385 | 0.272 |
| 10⁵ | 6.019 | 0.481 | 1.749 | 0.688 |
| 10⁶ (mixed_sign) | 71.01 | 8.24 | 8.62 | 1.68 |

The runner sweep (`--problem sorting --lengths 1000000,10000000 --distribution all --threads 8 --reps 5`) gives the same picture with 8 threads.
OpenMP reaches 3.0–8.2× (38–102% efficiency), and the optimized radix sort is 6.8–66× faster than sequential end-to-end at 10⁷.

What these show:
* **The optimized radix sort beats the sequential sort end-to-end** for n ≥ 10⁵ on every dataset, and from n = 10⁴ on random data.
  On random data (uniform, mixed_sign) it is ≈ 45× faster than `std::sort` end-to-end and ≈ 130× on kernel time.
* **Against 16-thread OpenMP the GPU does *not* always win end-to-end.**
  * On random data at 10⁶–10⁷ it is 2.7–4× faster (e.g. 20.4 vs 81.4 ms at 10⁷), and on nearly sorted data at 10⁷ it is 1.7× faster.
  * On sorted, reverse and duplicate data at 10⁷, OpenMP is faster (15.7 / 17.6 / 20.6 ms vs 20.5 / 19.0 / 23.8 ms), because the ≈ 13 ms of transfers outweigh the 7.3 ms kernel.
  * The same happens at 10⁵ and on sorted/reverse data at 10⁶.
  * On kernel time alone the GPU is faster in every 10⁶–10⁷ case.
* **The basic radix sort is ≈ 10× slower than the optimized one** (73.6 vs 7.3 ms at 10⁷). Both are memory-bandwidth bound.
  By a rough estimate, the 1-bit version moves ≈ 9 GB per sort (32 passes × keys, flags, scan levels and scatter) against ≈ 1 GB for the 4-bit version (8 passes × histogram read, scatter read and write). Both run at ≈ 120–130 GB/s effective.
  The basic version beats `std::sort` by ≈ 11× on random data but only by 1.7–2.2× on presorted or duplicate-heavy data, and it never beats 16-thread OpenMP end-to-end at 10⁷.
* **Radix sort time does not depend on the data** (7.28–7.35 ms for all six datasets). `std::sort` is 6× faster on presorted or duplicate-heavy data (≈ 150–190 ms vs ≈ 950 ms), so the GPU speedup over sequential falls from ≈ 45× to 6–11× on those datasets. The GPU is not slower there; the CPU baseline is faster.
* **Transfers dominate the GPU's end-to-end time.** At 10⁷, H2D and D2H of 40 MB each take ≈ 6 + 6.5 ms, about two thirds of the 20 ms total. The kernels alone take 7.3 ms.
* **OpenMP scales well on random data** (≈ 12× with 16 threads, 74–78%), helped by the chunk sorts doing less work (n·log(n/T) comparisons) and fitting in cache.
  On presorted data `std::sort` is already fast, so the memory-bound merge rounds dominate and efficiency drops to 41–64%.
  With 8 threads, mixed_sign at 10⁶ even showed 102% "efficiency", from the same effect.
* **Small n: fixed costs win.**
  At 10³, OpenMP (one parallel region for the chunk sorts plus one per merge round) is 3× slower than `std::sort`, and the GPU pays 26–98 kernel launches (≈ 7 µs each), so it is 14–45× slower.
  At 10⁴, OpenMP is 6.6× faster and the optimized GPU sort 1.7× faster than sequential, but the basic GPU sort is still 3× slower.

Bottlenecks and limitations found:
* **PCIe transfers** (pageable `cudaMemcpy`, ≈ 6–7 GB/s here) cost more than the optimized sort kernels themselves.
* **Basic radix: 32 passes × 7 launches.** The launch overhead and global-memory round trips dominate; this is the motivation for the 4-bit variant.
* **Optimized radix: digit-major table scan and four 1-bit splits per tile.** A larger digit (8 bits, 4 passes) with warp-level ranking would cut global traffic further, but was not implemented.
* **Keys only:** int32 keys with no attached values. n ≤ 2³¹−1, because offsets are 32-bit.
* **GPU memory:** the basic variant needs 3·n·4 bytes plus scan levels (≈ 120 MB for 10⁷), and the optimized variant 2·n·4 bytes plus a 16·n/1024 table. Both check free memory before allocating.
* **Run-to-run variation** of the GPU timings (see the start of this section).

### Monte Carlo π (Phase 5, AC power, time-based GPU warm-up)

`python -m engine.runner --problem monte_carlo --samples 100000,1000000,10000000,100000000 --threads 8 --reps 10` (median, ms; seed 20251201).
All three modes returned **identical counts** in every row.

| N | inside | π estimate | \|err\| | SE | Sequential | OpenMP (8 thr) S / E | CUDA kern / e2e | CUDA e2e S | CUDA Msamples/s |
|---|---|---|---|---|---|---|---|---|---|
| 10⁵ | 78 454 | 3.138160 | 3.4e-3 | 5.2e-3 | 0.135 | 2.3× / 28% | 0.032 / 0.057 | 2.4× | 3 142 |
| 10⁶ | 785 019 | 3.140076 | 1.5e-3 | 1.6e-3 | 1.404 | 3.2× / 40% | 0.056 / 0.091 | 15.4× | 17 960 |
| 10⁷ | 7 852 928 | 3.141171 | 4.2e-4 | 5.2e-4 | 14.03 | 3.4× / 42% | 0.211 / 0.253 | 55.5× | 47 413 |
| 10⁸ | 78 536 648 | 3.141466 | 1.3e-4 | 1.6e-4 | 261.1 | 6.7× / 84% | 1.728 / 1.801 | 145× | 57 868 |

The full self-test (16 threads, run after the other benchmarks) measured the same GPU times (0.192 and 1.717 ms at 10⁷ and 10⁸), but a slower, hotter CPU baseline.
There, OpenMP reached 15.5–15.6× at 10⁷–10⁸ (≈ 97% of 16 threads), and the GPU 148–186×.

What these show:
* **GPU acceleration is real end-to-end for N ≥ 10⁶.** There is no input transfer, and the only copy is 8 bytes (≈ 0.03–0.07 ms), so end-to-end time ≈ kernel time.
  At 10⁸ the GPU evaluates ≈ 58 billion samples/s (2 SplitMix64 hashes and an integer test each), against ≈ 0.3–0.7 billion/s on one CPU core.
* **At N = 10⁵ the GPU gains only 2.4×.** The fixed cost (kernel launch, counter reset and the copy, ≈ 0.05 ms) is comparable to the whole CPU loop (0.14 ms).
* **OpenMP efficiency depends on run length.** With 8 threads it is 28–42% for runs under 15 ms, where fork/join cost and turbo differences between one and eight active cores matter, and 84% at 10⁸.
  The 10⁸ figure is flattered by the slower (power-limited) single-core baseline in a 261 ms sequential run. Per-sample sequential speed dropped from 713 to 383 Msamples/s.
* **Statistics:** every `|err|/SE` ratio was below 1. Going from 10⁷ to 10⁸ samples reduced the error only from 4.2e-4 to 1.3e-4, as expected from 1/√N.

Known limitations:
* There is one CUDA variant only. Its 64-bit multiplies are the bottleneck; 32-bit generators would be faster but would need different CPU/GPU-identical logic.
* N ≤ 2⁶² (the sample counter). Very large N (≳ 10¹⁰) gives single kernels of more than about 0.2 s; around 10¹¹ samples a single launch would approach the Windows display-driver (TDR) timeout of about 2 s.
* The estimate's quality is limited by N, not by the implementation.

### Regression re-measurement with the time-based warm-up (Phase 5)

The same runner commands as in the sections above, re-run on AC power after the warm-up fix (medians, ms):

| Benchmark | Sequential | OpenMP (8 thr) | CUDA basic kern / e2e | CUDA optimized kern / e2e |
|---|---|---|---|---|
| matmul 1024³ | 93.31 | 18.75 | global 3.44 / 4.78 | tiled **2.64** / 4.05 (813 GFLOPS, 23× e2e) |
| reduction 10⁷ | 5.28 | 2.41 | 1.24 / 8.64 | 0.527 / 7.73 (152 GB/s) |
| histogram 10⁷, 256 bins, uniform | 14.13 | 3.49 | atomic 2.66 / 6.28 | shared 0.301 / 4.73 |
| histogram 10⁷, 256 bins, concentrated | 14.48 | 3.46 | atomic 5.34 / 8.99 | shared 0.293 / 6.37 |
| sorting 10⁷, uniform | 959.1 | 126.0 | 73.67 / 86.33 | 7.31 / 19.78 |
| sorting 10⁷, sorted | 163.7 | 26.5 | 73.66 / 87.41 | 7.31 / 20.45 |

All results were valid, and the conclusions of the earlier phases are unchanged.
* Matmul and the basic reduction kernel are ≈ 1.6× faster on the GPU than first reported.
* Histogram and sorting kernels are unchanged.
* Reduction end-to-end is still slower than the CPU.
* PCIe upload times vary between runs (3.5–6.0 ms for the same 40 MB).

## 12. C API summary

`PCL_API_VERSION` is 6.
Policy: existing functions and struct layouts are never changed. New functionality gets new functions and structs, and the version is bumped.
The Python bindings refuse to load a DLL with a different version, or with any struct whose size, alignment, field count, or field offsets/sizes/kinds differ from the ctypes definitions; the error names the field.

Phase 2 added:

| Function | Purpose |
|---|---|
| `pcl_fill_uniform_f64` | Deterministic float64 input (same values as `pcl_fill_uniform`) |
| `pcl_reduce_reference` | Compensated (Neumaier) reference sum and Σ\|xᵢ\| |
| `pcl_reduce_compute` | One untimed sum in a given mode |
| `pcl_reduce_benchmark` | Timed, validated sum, filling a `PclReduceResult` |
| `pcl_struct_size` | sizeof() of each public struct; the Python bindings verify every layout on load |

Phase 3 added:

| Function | Purpose |
|---|---|
| `pcl_hist_generate` | Deterministic int32 input from a `PclDistribution` (uniform, normal, skewed, concentrated) |
| `pcl_hist_compute` | One untimed histogram in a given mode (counts + out-of-range) |
| `pcl_hist_benchmark` | Timed histogram, every bin validated exactly, filling a `PclHistResult` |

`PclHistSpec { bins, min_value, max_value, reserved }` describes the bins. `pcl_struct_size` also covers the two new structs.

Phase 4 added:

| Function | Purpose |
|---|---|
| `pcl_sort_generate` | Deterministic int32 dataset from a `PclSortDistribution` (uniform, sorted, reverse, nearly sorted, duplicates, mixed sign) |
| `pcl_sort_compute` | One untimed sort (`in` and `out` may be the same array; n = 0 allowed) |
| `pcl_sort_benchmark` | Timed sort validated against a reference, for sortedness and as a permutation of the input, filling a `PclSortResult` (`out` must not alias `in`) |

Modes are shared by all problems: `0` sequential, `1` OpenMP, `2` basic CUDA (`PCL_MODE_CUDA_BASIC`, alias `PCL_MODE_CUDA_GLOBAL` for matmul), `3` optimized CUDA (`PCL_MODE_CUDA_OPTIMIZED`, alias `PCL_MODE_CUDA_TILED`).
For the histogram, mode 2 is the global-atomic kernel and mode 3 the shared-memory kernel.
For sorting, mode 2 is the 1-bit radix sort and mode 3 the 4-bit tiled radix sort.
For Monte Carlo π, mode 2 is the CUDA kernel; mode 3 is not defined and is rejected.

Phase 5 added:

| Function | Purpose |
|---|---|
| `pcl_mc_sample` | The generator: coordinates and inside flag of one sample (for independent checks) |
| `pcl_mc_compute` | One untimed count for a `PclMcSpec { samples, seed, cuda_block_size, cuda_grid_size }` |
| `pcl_mc_benchmark` | Timed count, validated exactly against the reference count, with π estimate, \|error\| and SE, filling a `PclMcResult` |

API v6 (Workload 6) added:

| Function | Purpose |
|---|---|
| `pcl_struct_field_offset` | Offset, size and kind of each field, plus struct size, alignment and field count |
| `pcl_build_info` | API/OpenMP versions, CUDA arch, MSVC/nvcc versions, build type and flags |
| `pcl_popeval_generate_tables` | Deterministic realistic (TierMind-style) or exact-integer tables + constants |
| `pcl_popeval_generate_population` | Deterministic populations (uniform, near-current, single-tier), optional invalid genes |
| `pcl_popeval_reference` | Sequential, compensated reference of the 11 raw aggregates |
| `pcl_popeval_derive` | Objectives F and constraints G from the aggregates |
| `pcl_popeval_memory_estimate` | Overflow-checked host/device memory estimate against the limits |
| `pcl_popeval_compute` / `_benchmark` | One untimed evaluation / timed benchmark in modes 0–3, after argument, spec, limit and memory validation; every measured run is validated |

`pcl_unittest.exe` tests internal helpers that are not in the public API. The full specification is in [docs/workload6_spec.md](docs/workload6_spec.md).

## 13. Error codes

| Code | Name | Meaning |
|---|---|---|
| 0 | `PCL_OK` | Success |
| 1 | `PCL_ERR_INVALID_ARGUMENT` | Bad dimensions or array length, null pointers, unknown mode or distribution, invalid bin count or range, or repetitions < 1 |
| 2 | `PCL_ERR_OUT_OF_MEMORY` | Host allocation failed, or the workload does not fit in free GPU memory |
| 3 | `PCL_ERR_OPENMP_UNAVAILABLE` | Library built without OpenMP |
| 4 | `PCL_ERR_CUDA_UNAVAILABLE` | No device, driver, or runtime |
| 5 | `PCL_ERR_CUDA_RUNTIME` | A CUDA call or kernel failed (the message names the call) |
| 6 | `PCL_ERR_VALIDATION_FAILED` | Output outside tolerance (timings are still returned) |
| 7 | `PCL_ERR_INTERNAL` | Unexpected C++ exception |

## 14. Interactive dashboard (Phase 6)

A multipage Streamlit application for running experiments interactively and analysing the results.
It calls the existing engine (`engine/runner.py` → `pcl_core.dll`). Nothing is simulated, and nothing runs until you press **Run experiment**.

### Setup and launch
The dashboard needs the native library from section 3 and the Python packages:

```powershell
pip install -r requirements.txt
```

Then launch it **from the repository root**, so that `.streamlit/config.toml` (the dark theme) is picked up:

```powershell
python -m streamlit run dashboard/app.py
```

Open **http://localhost:8501** in a browser.
* Stop the server (Ctrl+C) before rebuilding the engine. While it runs, it keeps `pcl_core.dll` loaded, and Windows then refuses to overwrite the file (`LNK1104`).
* Navigate with the sidebar. Reloading the browser tab starts a new session with an empty history.

### Pages
| Page | Purpose |
|---|---|
| **Overview** | Native engine status, OpenMP thread count, the CUDA device detected by the probe (name, compute capability, SMs, memory, runtime/driver), the five workloads, and a summary of this session's experiments. A *Re-check devices* button re-runs the probe. |
| **Experiment Workspace** | The central page: **one** workspace for all five workloads (see below). |
| **Comparison Studio** | Choose a workload, experiments, configurations and implementations. Shows a comparison table and charts for time, speedup, OpenMP efficiency, CUDA kernel vs end-to-end, and correctness. Configuration differences (sizes, bins, datasets, seed, repetitions, threads) are flagged. |
| **Performance Analytics** | Speedup and throughput vs input size, OpenMP thread scalability, GPU transfer overhead, kernel-only vs end-to-end speedup, and workload-specific views (contention, dataset dependence, Monte Carlo accuracy). Its **observations are generated from the session's results** and quote the measured numbers: CPU/GPU crossover, transfer-bound GPU runs, efficiency trends, tiling gain, atomic contention, data dependence and statistical error. A rule only fires when the data supports it. |
| **Experiment History** | All experiments of the session: filter by workload, inspect each one, select rows to send to the Comparison Studio, **export CSV** (one row per experiment × run × implementation; unmeasured values are empty cells), and **clear** with confirmation. |
| **About** | Execution models, workloads, architecture, methodology, speedup and efficiency definitions, and limitations. |

### Using the Experiment Workspace
1. **Choose the workload** in the selector: Matrix Multiplication, Reduction, Histogram, Sorting or Monte Carlo π. The configuration panel, the implementations and the explanations change with it.
2. **Choose the implementations.** Any combination of the workload's real variants is allowed: sequential only, OpenMP only, CUDA only, any pair, or all.
   CUDA variants are **hidden** when the probe finds no usable device; there is never a CPU fallback.
3. **Set the inputs.** Only parameters the engine supports are offered, each validated against the engine's limits.

   | Workload | Inputs |
   |---|---|
   | Matrix multiplication | Square presets (128–2048) or a custom m×k·k×n shape |
   | Reduction | Array length(s) and input values (random, zeros, ones, alternating) |
   | Histogram | Length(s), bin count(s), distribution(s) |
   | Sorting | Length(s) and dataset(s) |
   | Monte Carlo | Sample count(s), and CUDA threads per block and blocks |

   Selecting several values creates a **sweep**: one run per combination, up to 40 runs per experiment.
4. **Set the execution parameters:** OpenMP thread count(s) (several values make a scalability sweep), repetitions, the seed, and optionally the warm-up runs.
5. Press **Run experiment**. A progress bar shows each run, and experiments are serialised server-wide so that concurrent sessions cannot distort each other's GPU timings.
6. **Read the results.**
   * Metric cards: fastest end-to-end time, best speedup, correctness, and a workload-specific value (π estimate, fullest histogram bin, or reference sum).
   * A full table: median, minimum and standard deviation, H2D, D2H, end-to-end, speedup, kernel speedup, efficiency and throughput.
   * Charts:
     * a time breakdown (CPU compute vs GPU H2D + kernel + D2H);
     * speedup and throughput;
     * the actual histogram, for histograms;
     * numerical accuracy, for reductions;
     * scaling and comparison charts across the runs of a sweep (size, bin count, dataset, Monte Carlo accuracy vs N, thread scaling).

   Missing metrics are shown as "—", never as 0.
   Speedup and OpenMP efficiency need Sequential CPU **in the same run**; otherwise they are shown as unavailable.

### Design notes
* **Pure helpers, thin pages.** `ui/workload_config.py` (the registry of modes, parameters and limits, plus validation), `ui/execution.py` (sweep planning and runner calls), `ui/history.py` (flat table and CSV), `ui/charts.py` and `ui/analysis.py` contain no Streamlit code.
  They are unit-tested in `tests/test_dashboard_helpers.py`, together with Streamlit `AppTest` runs of every page, a UI-driven experiment, the clear-history flow, and hidden-GPU behaviour.
* **Caching.** Only the engine handle and the CUDA probe are cached (per server process). Benchmark results are never cached.
* **Storage.** History lives in `st.session_state`. Records hold configurations and metrics, plus at most the histogram's bin counts; input arrays are never stored.

### Limitations
* History is per browser session and is lost on reload; export CSV to keep it. There is no database.
* One experiment runs at a time per server, and a long sweep blocks the session until it finishes.
* Interactive size limits are below the engine's limits (e.g. matrices ≤ 4096, sorting ≤ 5·10⁷ keys, Monte Carlo ≤ 10¹⁰ samples) to keep runs within seconds and within GPU memory.
* The timing caveats of section 11 apply: power state, GPU clock ramp-up, CPU turbo decay, and PCIe variance.
