"""Overview: engine / device status, workloads and session summary."""
from __future__ import annotations

import streamlit as st

from ui import engine_state as es
from ui.components import badge, engine_status_banner, fmt, metric_card
from ui.history import flatten, summary_table
from ui.styling import page_header
from ui.workload_config import WORKLOAD_ORDER, WORKLOADS

page_header("Overview", "Parallel Computing Laboratory",
            "The same computation, three ways — sequential C++, multi-threaded OpenMP and NVIDIA CUDA — "
            "measured, validated against independent references and compared. Every number on these pages "
            "comes from a real run of the native engine in this session.")

env = es.environment()
engine_status_banner(env)

# ---------------------------------------------------------------- system
st.markdown("### System")
c = st.columns(4)
with c[0]:
    if env.engine_ok:
        metric_card("Native engine", "Loaded", f"pcl_core.dll · API v{env.api_version}", "good")
    else:
        metric_card("Native engine", "Not loaded", "see the error above", "bad")
with c[1]:
    metric_card("CPU parallelism", f"{env.openmp_max_threads or '—'} threads",
                env.openmp_label if env.engine_ok else "—", "blue")
with c[2]:
    if env.cuda_available:
        cc = env.cuda.get("compute_capability", "")
        full = env.cuda.get("name", "GPU")
        short = full.replace("NVIDIA ", "").replace("GeForce ", "")
        metric_card("CUDA device", short, f"{full} · compute capability {cc} · "
                                          f"{env.cuda.get('multiprocessors')} SMs", "cyan")
    else:
        metric_card("CUDA device", "Unavailable", env.cuda_message[:60] if env.engine_ok else "—", "warn")
with c[3]:
    if env.cuda_available:
        rt, drv = env.cuda.get("runtime_version", 0), env.cuda.get("driver_version", 0)
        metric_card("GPU memory", f"{env.cuda.get('total_mem_mb', 0) / 1024:.1f} GB",
                    f"{env.cuda.get('free_mem_mb', 0) / 1024:.1f} GB free at probe · CUDA runtime "
                    f"{rt // 1000}.{(rt % 1000) // 10} / driver {drv // 1000}.{(drv % 1000) // 10}", "violet")
    else:
        metric_card("GPU memory", "—", "", "violet")
if env.engine_ok:
    cols = st.columns([4, 1])
    cols[0].caption(f"Engine: `{env.dll_path}` · CUDA probe: {env.cuda_message}")
    if cols[1].button("Re-check devices", icon=":material/refresh:", use_container_width=True):
        es.refresh_environment()
        st.rerun()

# ---------------------------------------------------------------- modes
st.markdown("### Execution modes")
m = st.columns(3)
m[0].markdown("**Sequential CPU** " + badge("baseline", "info") +
              "<br><span style='color:#8592A8'>Single-threaded C++17 — the reference for speedup.</span>",
              unsafe_allow_html=True)
m[1].markdown("**OpenMP CPU** " + badge(f"up to {env.openmp_max_threads or '—'} threads", "info") +
              "<br><span style='color:#8592A8'>Shared-memory multithreading on the CPU cores.</span>",
              unsafe_allow_html=True)
m[2].markdown("**CUDA GPU** " + (badge("available", "ok") if env.cuda_available else badge("unavailable", "warn")) +
              "<br><span style='color:#8592A8'>Kernels on the GPU; kernel-only and end-to-end times "
              "(including host↔device copies) are reported separately.</span>", unsafe_allow_html=True)

# ---------------------------------------------------------------- workloads
st.markdown("### Workloads")
cols = st.columns(5)
for col, key in zip(cols, WORKLOAD_ORDER):
    spec = WORKLOADS[key]
    variants = len([x for x in spec.modes if env.cuda_available or not x.is_cuda])
    col.markdown(f"""<div class="pcl-wl"><div class="t">{spec.title}</div><div class="s">{spec.short}</div>
        <div class="d">{spec.description}</div>
        <div class="d" style="margin-top:.5rem">{variants} implementation{'s' if variants != 1 else ''} available</div>
        </div>""", unsafe_allow_html=True)
st.page_link("pages/02_Experiment_Workspace.py", label="Open the Experiment Workspace",
             icon=":material/arrow_forward:")

# ---------------------------------------------------------------- session
st.markdown("### This session")
history = es.history()
if not history:
    st.info("No experiments yet. Results appear here after you run one in the Experiment Workspace — "
            "nothing is pre-loaded or simulated.")
else:
    df = flatten(history)
    ok = df[df["status"] == "OK"]
    c = st.columns(4)
    with c[0]:
        metric_card("Experiments", str(len(history)), f"{len(df)} measured results", "blue")
    with c[1]:
        n_valid = sum(1 for v in df["valid"] if v is True)
        n_run = int(df["status"].isin(["OK", "VALIDATION_FAILED"]).sum())
        metric_card("Validated", f"{n_valid}/{n_run}", "results matching their reference",
                    "good" if n_valid == n_run else "bad")
    with c[2]:
        omp = ok[ok["mode"] == "openmp"].dropna(subset=["speedup"])
        if omp.empty:
            metric_card("Best OpenMP speedup", "—", "run OpenMP with Sequential", "cyan")
        else:
            b = omp.loc[omp["speedup"].idxmax()]
            metric_card("Best OpenMP speedup", f"{b['speedup']:.2f}×",
                        f"{WORKLOADS[b['workload']].title} · {b['run']} · {int(b['threads'])} thr", "cyan")
    with c[3]:
        gpu = ok[ok["is_cuda"].astype(bool)].dropna(subset=["speedup"])
        if gpu.empty:
            metric_card("Best CUDA speedup (e2e)", "—", "run a CUDA mode with Sequential", "violet")
        else:
            b = gpu.loc[gpu["speedup"].idxmax()]
            metric_card("Best CUDA speedup (e2e)", f"{b['speedup']:.2f}×",
                        f"{b['mode_title']} · {b['run']}", "violet")
    st.markdown("**Recent experiments**")
    st.dataframe(summary_table(list(reversed(history))[:8]), hide_index=True, use_container_width=True)
    st.caption(f"Fastest results so far: " + ", ".join(
        f"{WORKLOADS[w].title} {fmt(g['end_to_end_ms'].min(), '.3g', ' ms')}"
        for w, g in ok.groupby("workload")))
