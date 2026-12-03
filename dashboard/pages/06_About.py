"""About: the engineering behind PAGP."""
from __future__ import annotations

import platform

import streamlit as st

from ui import engine_state as es
from ui.components import kv_panel
from ui.styling import page_header, section
from ui.workload_config import WORKLOAD_ORDER, WORKLOADS

page_header("About", "The engineering behind PAGP",
            "A native C++ engine with sequential, OpenMP and CUDA implementations of six workloads, a Python "
            "orchestration and benchmarking layer, and this Streamlit front end. This page describes how the "
            "numbers are produced; it makes no claim about results beyond what you measure.")

section("Project overview", "01")
st.markdown("""
PAGP (Parallel Computing Laboratory) compares **sequential CPU**, **parallel CPU (OpenMP)** and **GPU (CUDA)**
implementations of the same computations. Each workload has genuinely parallel algorithms, an independent
correctness reference and a benchmark protocol that keeps kernel time and end-to-end time apart. Results are
never simulated: every value in the application comes from the native engine running on this machine.
""")

section("Architecture", "02")
ARCH = """
<svg viewBox="0 0 980 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="PAGP architecture"
     style="width:100%;max-width:980px;font-family:Inter,Segoe UI,sans-serif">
  <defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
    <path d="M0,0 L10,5 L0,10 z" fill="#64748B"/></marker></defs>
  <g font-size="13">
    <rect x="10" y="20" width="200" height="110" rx="6" fill="#111824" stroke="#263345"/>
    <text x="26" y="46" fill="#E8EEF7" font-weight="650">Streamlit front end</text>
    <text x="26" y="68" fill="#94A3B8" font-size="11.5">dashboard/app.py · pages/</text>
    <text x="26" y="86" fill="#94A3B8" font-size="11.5">ui/: theme, forms, charts,</text>
    <text x="26" y="102" fill="#94A3B8" font-size="11.5">history, analysis</text>

    <rect x="260" y="20" width="220" height="110" rx="6" fill="#111824" stroke="#263345"/>
    <text x="276" y="46" fill="#E8EEF7" font-weight="650">Python engine</text>
    <text x="276" y="68" fill="#94A3B8" font-size="11.5">runner.py · metrics.py</text>
    <text x="276" y="86" fill="#94A3B8" font-size="11.5">popeval_experiments.py (driver)</text>
    <text x="276" y="102" fill="#94A3B8" font-size="11.5">native.py: ctypes bindings</text>

    <rect x="530" y="20" width="200" height="110" rx="6" fill="#111824" stroke="#4C8DFF"/>
    <text x="546" y="46" fill="#E8EEF7" font-weight="650">pcl_core.dll</text>
    <text x="546" y="68" fill="#94A3B8" font-size="11.5">C API (pcl_api.h, v6)</text>
    <text x="546" y="86" fill="#94A3B8" font-size="11.5">timing · validation</text>
    <text x="546" y="102" fill="#94A3B8" font-size="11.5">memory estimates</text>

    <rect x="780" y="10" width="190" height="56" rx="6" fill="#172130" stroke="#263345"/>
    <text x="796" y="34" fill="#E8EEF7" font-weight="600">Sequential C++17</text>
    <text x="796" y="52" fill="#94A3B8" font-size="11.5">reference + baseline</text>
    <rect x="780" y="76" width="190" height="56" rx="6" fill="#172130" stroke="#263345"/>
    <text x="796" y="100" fill="#E8EEF7" font-weight="600">OpenMP</text>
    <text x="796" y="118" fill="#94A3B8" font-size="11.5">CPU thread teams</text>
    <rect x="780" y="142" width="190" height="56" rx="6" fill="#172130" stroke="#22D3EE"/>
    <text x="796" y="166" fill="#22D3EE" font-weight="600">CUDA kernels</text>
    <text x="796" y="184" fill="#94A3B8" font-size="11.5">sm_86 · CUDA events</text>

    <line x1="210" y1="75" x2="258" y2="75" stroke="#64748B" stroke-width="1.5" marker-end="url(#ar)"/>
    <line x1="480" y1="75" x2="528" y2="75" stroke="#64748B" stroke-width="1.5" marker-end="url(#ar)"/>
    <line x1="730" y1="60" x2="778" y2="38" stroke="#64748B" stroke-width="1.5" marker-end="url(#ar)"/>
    <line x1="730" y1="78" x2="778" y2="104" stroke="#64748B" stroke-width="1.5" marker-end="url(#ar)"/>
    <line x1="730" y1="100" x2="778" y2="168" stroke="#64748B" stroke-width="1.5" marker-end="url(#ar)"/>

    <rect x="260" y="170" width="470" height="56" rx="6" fill="none" stroke="#263345" stroke-dasharray="4 4"/>
    <text x="276" y="194" fill="#E8EEF7" font-weight="600" font-size="12.5">results/popeval/&lt;run&gt;/</text>
    <text x="276" y="212" fill="#94A3B8" font-size="11.5">results.jsonl · manifest.json · results.csv · summary.json</text>
    <line x1="370" y1="130" x2="370" y2="168" stroke="#64748B" stroke-width="1.5" marker-end="url(#ar)"/>
    <line x1="258" y1="198" x2="110" y2="198" stroke="#64748B" stroke-width="1.5"/>
    <line x1="110" y1="198" x2="110" y2="132" stroke="#64748B" stroke-width="1.5" marker-end="url(#ar)"/>
    <text x="118" y="190" fill="#64748B" font-size="11">read only</text>
    <text x="10" y="270" fill="#64748B" font-size="11.5">Benchmarks run inside the DLL: Python calls each benchmark once,
      so interpreter overhead is never measured.</text>
  </g>
</svg>
"""
st.markdown(ARCH, unsafe_allow_html=True)

c1, c2 = st.columns(2, gap="large")
with c1:
    section("Native C++ engine", "03")
    st.markdown("""
- C++17 shared library with a stable C API (`core/include/pcl_api.h`, API v6) and ABI layout checks.
- Built with CMake + Ninja: MSVC (toolset 14.39), CUDA 12.6, `sm_86`, Release flags.
- Inputs are generated deterministically from the seed with counter-based generators; every
  implementation receives identical data.
""")
    section("OpenMP parallelism", "04")
    st.markdown("""
- Shared-memory thread teams on the CPU cores: `parallel for`, `reduction` clauses, thread-private
  partial results (histograms, population rows) merged in a fixed order.
- The actual team size is reported; efficiency = speedup / threads used.
- Population fitness offers population-parallel (bit-identical to sequential) and item-parallel strategies with
  static or dynamic scheduling.
""")
    section("CUDA implementations", "05")
    st.markdown("""
- Each workload has a basic and, where meaningful, an optimized kernel: shared-memory tiling (matrix
  multiplication), warp shuffles (reduction), per-warp sub-histograms, 4-bit LSD radix sort, candidate tiling
  with resident tables (population fitness).
- Registers per thread and local memory are read with `cudaFuncGetAttributes`; a block size a kernel cannot
  run is rejected, never adapted.
- No CUDA mode ever falls back to the CPU: an unusable device is reported as *CUDA unavailable*.
""")
with c2:
    section("Python orchestration and benchmarking", "06")
    st.markdown("""
- `engine/native.py` wraps the C API with ctypes; `engine/runner.py` builds inputs, computes references once
  and benchmarks each requested mode; `engine/metrics.py` derives speedup, efficiency, throughput and transfer
  overhead from the returned timings.
- `engine/popeval_experiments.py` runs the bounded Workload 6 matrix (E1–E4, smoke) with JSONL records, an
  atomic manifest, safe resume and build/hardware provenance.
""")
    section("Streamlit front end", "07")
    st.markdown("""
- Six pages over one shared design system (`dashboard/ui/`): workload forms, result rendering, Plotly chart
  helpers, history and data-driven analysis are separate modules.
- The front end never computes benchmark results itself; it only calls the engine and reads driver records.
- Session results live in the browser session; experiments are serialized by a process-wide lock so two
  sessions never benchmark the GPU at the same time.
""")
    section("Benchmark methodology", "08")
    st.markdown("""
- **CPU timing:** `std::chrono::steady_clock` around the computation only.
- **GPU timing:** CUDA events. *Kernel* = the kernels; *H2D* / *D2H* = the copies; *end-to-end* = H2D + kernel +
  D2H. Context creation, allocation and a one-time resident-table upload are excluded and reported separately.
- **Warm-up:** 1 CPU / 2 GPU runs by default; GPU warm-up lasts at least 500 ms.
- **Statistics:** the median is the headline value, with minimum and standard deviation; population fitness also reports quartiles (≥ 8 samples).
- **Speedup** = T_sequential / T_end-to-end; the kernel-only speedup is labelled separately. No "GPU efficiency"
  is reported — there is no meaningful processor count to divide by.
""")

section("Correctness and validation", "09")
st.markdown("""
| Workload | Rule |
|---|---|
| Matrix multiplication | element-wise tolerance scaled with √k (GPU FMA rounding) |
| Reduction | worst-case floating-point bound against a compensated (Neumaier) sum |
| Histogram, sorting, Monte Carlo | exact equality with the reference (integer results) |
| Population fitness | every measured run vs a compensated reference: bit-exact on exact-integer tables, within the reduction error bound on realistic tables; counts always exact |

A result that fails validation keeps its timings but gets no speedup, efficiency or throughput, and is never
reported as a successful benchmark.
""")

section("Workloads", "10")
for key in WORKLOAD_ORDER:
    spec = WORKLOADS[key]
    with st.expander(f"{spec.title} — {spec.short}"):
        st.markdown(spec.description)
        for m in spec.modes:
            st.markdown(f"- **{m.title}** — {m.description}")
        for n in spec.notes:
            st.caption(n)

section("Hardware and software environment", "11")
env = es.environment()
b = env.build
pairs = [("Operating system", f"{platform.system()} {platform.release()} ({platform.version()})"),
         ("Python", platform.python_version()),
         ("Native engine", f"API v{env.api_version} · {b.get('build_type', '—')} · CUDA {b.get('nvcc_version', '—')} · "
                           f"sm_{b.get('cuda_arch', '—')}" if env.engine_ok else "not loaded"),
         ("OpenMP", env.openmp_label if env.engine_ok else "—"),
         ("CPU threads", str(env.openmp_max_threads or "—"))]
if env.cuda_available:
    pairs += [("GPU", f"{env.cuda.get('name')} · CC {env.cuda.get('compute_capability')} · "
                      f"{env.cuda.get('multiprocessors')} SMs · {env.cuda.get('total_mem_mb', 0) / 1024:.1f} GB"),
              ("CUDA", env.cuda_versions)]
else:
    pairs.append(("GPU", "CUDA unavailable"))
kv_panel(pairs, "Detected on this machine")

section("Known limitations", "12")
st.markdown("""
- Session results are kept in the browser session only; use **Export CSV** to keep them.
- Laptop power state and thermal limits change clock speeds; compare modes measured in the same run.
- Interactive input limits are lower than the engine's limits to keep runs within seconds and within memory.
- The Workload 6 optimized-CUDA defaults are provisional until the full E3 tuning run is complete.
""")

section("References and acknowledgements", "13")
st.markdown("""
- OpenMP Architecture Review Board, *OpenMP Application Programming Interface*.
- NVIDIA, *CUDA C++ Programming Guide* and *CUDA C++ Best Practices Guide*.
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms* (summation error bounds).
- G. L. Steele, D. Lea, C. H. Flood, *Fast Splittable Pseudorandom Number Generators* (SplitMix64).
- Built with C++17, CUDA, Python, NumPy, pandas, Plotly and Streamlit.
""")
