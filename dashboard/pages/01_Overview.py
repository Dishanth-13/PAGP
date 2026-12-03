"""Overview: what PAGP is, the real system, the six workloads and recent activity."""
from __future__ import annotations

import html

import streamlit as st

from ui import driver_runs
from ui import engine_state as es
from ui.components import badge, empty_state, fmt, metric_card, mode_tags
from ui.history import flatten, summary_table
from ui.styling import page_header, section
from ui.workload_config import WORKLOAD_ORDER, WORKLOADS

page_header(
    "PAGP", "PAGP — Parallel Computing Laboratory",
    "One native C++ engine, three ways to execute the same computation: <b>sequential CPU</b>, "
    "<b>OpenMP CPU</b> threads and <b>CUDA GPU</b> kernels. Every run is timed inside the engine, validated "
    "against an independent reference and reported with its kernel and end-to-end costs kept apart. "
    "Nothing on these pages is simulated.")

env = es.environment()
if not env.engine_ok:
    st.error(f"Native engine not loaded: {env.engine_error}\n\nBuild it with `cmd /c scripts\\build.cmd Release` "
             "and restart the app.")

# ------------------------------------------------------------------ system
section("System", "01")
c = st.columns(4)
with c[0]:
    if env.engine_ok:
        b = env.build
        metric_card("Native engine", "Loaded", f"API v{env.api_version} · {b.get('build_type', '?')} build · "
                    f"MSVC {str(b.get('msvc_full_ver', ''))[:2]}.{str(b.get('msvc_full_ver', ''))[2:4]}", "good")
    else:
        metric_card("Native engine", "Not loaded", "see the error above", "bad")
with c[1]:
    metric_card("OpenMP", f"{env.openmp_max_threads or '—'}", env.openmp_label if env.engine_ok else "—",
                "blue", unit="threads")
with c[2]:
    if env.cuda_available:
        full = env.cuda.get("name", "GPU")
        metric_card("CUDA device", full.replace("NVIDIA ", "").replace("GeForce ", ""),
                    f"{full} · CC {env.cuda.get('compute_capability')} · "
                    f"{env.cuda.get('multiprocessors')} SMs · built for sm_{env.build.get('cuda_arch', '?')}", "cyan")
    else:
        metric_card("CUDA device", "Unavailable", (env.cuda_message or "")[:80] if env.engine_ok else "—", "warn")
with c[3]:
    if env.cuda_available:
        metric_card("GPU memory", f"{env.cuda.get('total_mem_mb', 0) / 1024:.1f}",
                    f"{env.cuda.get('free_mem_mb', 0) / 1024:.1f} GB free at probe · CUDA {env.cuda_versions}",
                    "violet", unit="GB")
    else:
        metric_card("GPU memory", "—", "no CUDA device", "muted")
if env.engine_ok:
    cols = st.columns([3, 1])
    cols[0].caption(f"Engine `{env.dll_path}` · CUDA probe: {env.cuda_message}")
    if cols[1].button("Re-check devices", icon=":material/refresh:", use_container_width=True):
        es.refresh_environment()
        st.rerun()

# ------------------------------------------------------------------ modes
section("Execution models", "02")
m = st.columns(3)
for col, (title, kind, text) in zip(m, (
        ("Sequential CPU", "cpu", "Single-threaded C++17. The baseline every speedup is measured against."),
        ("OpenMP CPU", "cpu", f"Shared-memory threads on the CPU cores (up to {env.openmp_max_threads or '—'} "
                              "here). Efficiency = speedup / threads."),
        ("CUDA GPU", "gpu" if env.cuda_available else "warn",
         "Data-parallel kernels. Kernel time and end-to-end time (with host↔device copies) are reported "
         "separately; a CUDA mode never falls back to the CPU."))):
    col.markdown(f'<div class="pg-panel"><div style="font-weight:620;margin-bottom:.25rem">{title} '
                 f'{badge("available" if kind != "warn" else "unavailable", "ok" if kind != "warn" else "warn")}'
                 f'</div><div style="color:var(--muted);font-size:.84rem;line-height:1.45">{text}</div></div>',
                 unsafe_allow_html=True)

# ------------------------------------------------------------------ workloads
section("Workloads", "03")
_INPUTS = {
    "matmul": "m×k · k×n float32 matrices",
    "reduction": "n float64 values; random / constant / alternating",
    "histogram": "n int32 values; bins; 4 distributions",
    "sorting": "n int32 keys; 6 datasets",
    "monte_carlo": "N samples; seed",
    "popeval": "N items × P candidates; table and population kind",
}
for row_start in (0, 3):
    cols = st.columns(3)
    for col, key in zip(cols, WORKLOAD_ORDER[row_start:row_start + 3]):
        spec = WORKLOADS[key]
        with col:
            st.markdown(
                f"""<div class="pg-wl"><div class="i">W{WORKLOAD_ORDER.index(key) + 1}</div>
                <div class="t">{html.escape(spec.title)}</div><div class="s">{html.escape(spec.short)}</div>
                <div class="d">{html.escape(spec.description)}<br><span style="color:var(--faint)">Inputs:</span>
                {html.escape(_INPUTS[key])}</div>
                <div class="m">{mode_tags(spec.modes, env.cuda_available)}</div></div>""",
                unsafe_allow_html=True)
            if st.button("Open in workspace", key=f"ov_open_{key}", icon=":material/arrow_forward:",
                         use_container_width=True):
                st.session_state["ws_workload"] = key
                st.switch_page("pages/02_Experiment_Workspace.py")

# ------------------------------------------------------------------ activity
section("Recent activity", "04")
history = es.history()
runs = driver_runs.list_runs()
if not history:
    empty_state("Results appear here after you run an experiment in the Experiment Workspace. Nothing is "
                "pre-loaded or simulated.", "pages/02_Experiment_Workspace.py", "Open the Experiment Workspace",
                title="No experiments in this session yet")
else:
    df = flatten(history)
    ok = df[df["status"] == "OK"]
    latest = history[-1]
    c = st.columns(4)
    with c[0]:
        metric_card("Latest experiment", latest["id"], f"{latest['workload_title']} · {latest['created'][11:]} · "
                    f"{latest['status']}", "blue")
    with c[1]:
        metric_card("Workloads tested", str(df["workload"].nunique()),
                    ", ".join(WORKLOADS[w].title for w in df["workload"].unique())[:90], "violet")
    with c[2]:
        sp = ok[ok["mode"] != "sequential"].dropna(subset=["speedup"])
        if sp.empty:
            metric_card("Best measured speedup", "—", "needs Sequential CPU in the same run", "cyan")
        else:
            b = sp.loc[sp["speedup"].idxmax()]
            metric_card("Best measured speedup", f"{b['speedup']:.2f}×",
                        f"{b['mode_title']} · {WORKLOADS[b['workload']].title} · {b['run']} (end-to-end)", "cyan")
    with c[3]:
        n_valid = sum(1 for v in df["valid"] if v is True)
        n_run = int(df["status"].isin(["OK", "VALIDATION_FAILED"]).sum())
        metric_card("Validation", f"{n_valid}/{n_run}", "results matching their reference",
                    "good" if n_valid == n_run and n_run else "bad")
    st.markdown("")
    st.dataframe(summary_table(list(reversed(history))[:8]), hide_index=True, use_container_width=True,
                 column_config={"Best speedup": st.column_config.NumberColumn(format="%.2f×"),
                                "Fastest e2e (ms)": st.column_config.NumberColumn(format="%.4g")})
if runs:
    latest = runs[0]
    st.caption(f"Experiment-driver runs on disk (Workload 6): {len(runs)} · latest {latest['run_id']} "
               f"({latest['kind']}, {latest['status']}, {latest['records']} records, commit {latest['commit']}"
               f"{', dirty tree' if latest['dirty_tree'] else ''}) — browse them in Experiment History.")
