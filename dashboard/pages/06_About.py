"""About: objectives, execution models, methodology and limitations."""
from __future__ import annotations

import streamlit as st

from ui.styling import page_header
from ui.workload_config import WORKLOAD_ORDER, WORKLOADS

page_header("About", "How the laboratory works",
            "Objectives, execution models, native architecture and the benchmarking methodology behind every "
            "number in this dashboard.")

st.markdown("""
### Objective
Compare **sequential CPU**, **parallel CPU (OpenMP)** and **GPU (CUDA)** implementations of the same
computations, with genuine parallel algorithms, exact or bounded correctness checks and honest timing. Results
are never simulated: every value comes from the native engine running on this machine.

### Execution models
| Model | How it runs | Where the parallelism comes from |
|---|---|---|
| Sequential CPU | One C++17 thread | — (baseline for speedup) |
| OpenMP CPU | A team of threads sharing memory | Loop iterations or data chunks split across cores; private partial results avoid races |
| CUDA GPU | Thousands of lightweight threads in blocks on the GPU's streaming multiprocessors | Data-parallel kernels; shared memory, warp shuffles and atomics for cooperation |
""")

st.markdown("### Workloads")
for key in WORKLOAD_ORDER:
    spec = WORKLOADS[key]
    with st.expander(f"{spec.title} — {spec.short}"):
        st.markdown(spec.description)
        for m in spec.modes:
            st.markdown(f"- **{m.title}** — {m.description}")
        for n in spec.notes:
            st.caption(n)

st.markdown("""
### Native architecture
```
Streamlit dashboard (dashboard/)  →  engine/ (Python: runner, metrics, ctypes bindings)
        →  pcl_core.dll  (C API: core/include/pcl_api.h)
        →  sequential C++ · OpenMP · CUDA kernels (core/algorithms/*)
```
The engine is built with CMake + Ninja (MSVC 19.39, CUDA 12.6, `sm_86`). All timing and validation happen inside
the native library; Python only calls each benchmark once, so interpreter overhead is never measured.

### Benchmark methodology
- **CPU timing:** `std::chrono::steady_clock` around the computation only (inputs prepared beforehand; for sorting
  the unsorted input is restored untimed before each repetition).
- **GPU timing:** CUDA events. *Kernel* = the kernels (plus counter resets where needed); *H2D* / *D2H* = the
  copies; *end-to-end* = H2D + kernel + D2H. Device allocation and context creation are excluded.
- **Warm-up:** 1 CPU / 2 GPU untimed runs by default, and the GPU warm-up lasts at least 500 ms so that the GPU
  has left its idle clock state. A warm-up of 0 measures cold behaviour deliberately.
- **Statistics:** the **median** of the repetitions is the headline value; minimum and sample standard deviation
  are reported alongside.
- **Inputs:** generated deterministically from the seed with counter-based generators — every implementation
  receives identical data.

### Speedup and efficiency
- **Speedup** S = T_sequential / T_mode, using **end-to-end** time for CUDA so that transfers are counted. The
  kernel-only speedup is shown separately and labelled as such.
- **OpenMP efficiency** E = S / P, with P the number of threads actually used.
- **No GPU efficiency** is reported: there is no meaningful processor count to divide by.
- Speedup needs the Sequential CPU result **from the same run**; when it is not selected, speedup is shown as
  unavailable rather than estimated.

### Correctness
Matrix multiplication: element-wise tolerance scaled with √k (GPU FMA rounding). Reduction: worst-case
floating-point bound against a compensated sum. Histogram, sorting and Monte Carlo: **exact** equality with the
reference (integer results). Invalid results are flagged, never hidden.

### Known limitations
- Results live in the browser session only; use **Export CSV** to keep them.
- Experiments run one at a time per server (a lock prevents concurrent GPU benchmarks distorting each other).
- Laptop power state matters: on battery the GPU and CPU are clocked down; the CPU's single-core turbo also decays
  during long runs, which shifts speedup and efficiency figures. Compare modes measured in the same run.
- CUDA variants are hidden when no CUDA device is usable; there is never a CPU fallback for a CUDA mode.
- Interactive size limits are lower than the engine's limits to keep runs within seconds and within GPU memory.
""")
