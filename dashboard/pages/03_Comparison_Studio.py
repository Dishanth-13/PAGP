"""Comparison Studio: compare implementations and configurations of one workload."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import charts
from ui import engine_state as es
from ui.components import empty_state, kv_panel, selector
from ui.history import config_differences, filter_history, flatten, runs_for
from ui.results import results_table
from ui.styling import page_header, section
from ui.workload_config import WORKLOAD_ORDER, WORKLOADS

page_header("Comparison Studio", "Compare implementations and configurations",
            "Choose a workload, a comparison and the runs to include. Only results of the same workload are "
            "compared; any difference in inputs, seed or repetitions between the selected runs is flagged.")

history = es.history()
if not history:
    empty_state("Run at least one experiment in the Experiment Workspace — comparisons use only measured results.",
                "pages/02_Experiment_Workspace.py", "Open the Experiment Workspace", title="Nothing to compare yet")
    st.stop()

available = [w for w in WORKLOAD_ORDER if filter_history(history, w)]
preselect = st.session_state.pop("compare_preselect", None)   # set by Experiment History
if preselect and preselect["workload"] in available:
    st.session_state["cmp_workload"] = preselect["workload"]
workload = selector("Workload", available, lambda k: WORKLOADS[k].title, key="cmp_workload",
                    default=available[0])
spec = WORKLOADS[workload]
order = [m.label for m in spec.modes]
exps = filter_history(history, workload)

PRESETS = {
    "All implementations": None,
    "Sequential vs OpenMP": {"sequential", "openmp"},
    "Sequential vs CUDA": {"sequential"} | {m.label for m in spec.modes if m.is_cuda},
    "Basic vs optimized CUDA": {m.label for m in spec.modes if m.is_cuda},
    "OpenMP configurations": {"openmp"},
    "CUDA configurations": {m.label for m in spec.modes if m.is_cuda},
}
if len([m for m in spec.modes if m.is_cuda]) < 2:
    PRESETS.pop("Basic vs optimized CUDA")

section("Selection", "01")
c1, c2 = st.columns([1.3, 1], gap="large")
with c1:
    preset = st.radio("Comparison", list(PRESETS), horizontal=True, key=f"cmp_preset_{workload}")
    labels = {e["id"]: f"{e['id']} · {e['created'][11:]} · {len(e['runs'])} run(s) · {e['status']}" for e in exps}
    default_ids = [i for i in (preselect or {}).get("ids", []) if i in labels] or [exps[-1]["id"]]
    chosen = st.multiselect("Experiments", list(labels), default=default_ids, format_func=lambda i: labels[i],
                            key=f"cmp_exps_{workload}")
if not chosen:
    st.info("Select at least one experiment.")
    st.stop()
runs = runs_for(history, chosen)
run_keys = [f"{r['experiment_id']} · {r['label']}" for r in runs]
modes_present = [m for m in order if any(row["mode"] == m for r in runs for row in r["rows"])]
wanted = PRESETS[preset]
default_modes = [m for m in modes_present if wanted is None or m in wanted]
with c1:
    picked = st.multiselect("Configurations (runs)", run_keys, default=run_keys[: min(len(run_keys), 6)],
                            key=f"cmp_runs_{workload}_{'-'.join(chosen)}")
with c2:
    mode_pick = st.pills("Implementations", modes_present, selection_mode="multi", default=default_modes,
                         format_func=lambda lbl: spec.mode_by_label(lbl).title,
                         key=f"cmp_modes_{workload}_{preset}")
if wanted is not None and not default_modes:
    st.info(f"The selected experiments contain no results for “{preset}”. Run those implementations first.")
if not picked or not mode_pick:
    st.info("Select at least one configuration and one implementation.")
    st.stop()

sel_runs = [r for r, k in zip(runs, run_keys) if k in picked]
diffs = config_differences(sel_runs, workload)

records = []
for e in history:
    if e["id"] not in chosen:
        continue
    keep = [r for r in e["runs"] if f"{e['id']} · {r['label']}" in picked]
    if keep:
        records.append({**e, "runs": keep})
df = flatten(records)
df = df[df["mode"].isin(mode_pick)].copy()
df["config"] = df["experiment_id"] + " · " + df["run"]
df["series"] = [f"{t} · {v}" if isinstance(v, str) and v else t for t, v in zip(df["mode_title"], df["variant"])]
df["label"] = df["config"] + " · " + df["series"]

with c2:
    size_only = set(diffs) <= {"n", "m", "k", "samples", "population"} and diffs
    if diffs:
        kind = st.info if size_only else st.warning
        kind("Configurations differ in: " + "; ".join(f"**{k}** ({', '.join(v)})" for k, v in diffs.items()) +
             (". Comparing across input sizes: each speedup is relative to the sequential result of its own run."
              if size_only else ". Times are only directly comparable for identical inputs; speedups are each "
                                "relative to the sequential result of their own run."))
    else:
        st.success("All selected runs used identical inputs, seed and repetitions.")
    kv_panel([("Workload", spec.title), ("Comparison", preset),
              ("Results", f"{len(df)} ({df['status'].eq('OK').sum()} OK)"),
              ("Configurations", f"{df['config'].nunique()}"),
              ("Implementations", ", ".join(spec.mode_by_label(m).title for m in mode_pick))], "What is compared")

section("Results", "02")
table = results_table(df, spec.throughput_unit, workload)
table.insert(0, "Configuration", df["config"].values)
st.dataframe(table, hide_index=True, use_container_width=True)
st.caption("Compute = CPU computation or GPU kernel only; end-to-end adds host↔device copies. "
           "Speedups are end-to-end vs the Sequential CPU result of the same run; '—' = not measured.")

section("Charts", "03")
multi = df["config"].nunique() > 1
ok = df[df["status"] == "OK"]
tabs = st.tabs(["Execution time", "Speedup", "Throughput", "OpenMP efficiency", "CUDA compute vs end-to-end",
                "Transfer overhead", "Memory", "Correctness"])
with tabs[0]:
    if multi:
        st.plotly_chart(charts.metric_bars(ok, "config", "end_to_end_ms", "End-to-end time (median)", "ms",
                                           color="series", log_y=bool(ok["end_to_end_ms"].max() /
                                                                     max(ok["end_to_end_ms"].min(), 1e-9) > 50)),
                        use_container_width=True)
    else:
        st.plotly_chart(charts.time_breakdown(df, order), use_container_width=True)
with tabs[1]:
    sp = ok[ok["mode"] != "sequential"]
    st.plotly_chart(charts.metric_bars(sp, "config", "speedup", "End-to-end speedup vs sequential", "×",
                                       color="series", text_fmt=".2f",
                                       note="Speedup needs Sequential CPU in the same run.")
                    if multi else charts.speedup_bars(df), use_container_width=True)
with tabs[2]:
    st.plotly_chart(charts.metric_bars(ok, "config", "throughput", f"Throughput ({spec.throughput_unit})",
                                       spec.throughput_unit, color="series", text_fmt=",.4g"),
                    use_container_width=True)
with tabs[3]:
    omp = ok[ok["mode"] == "openmp"].dropna(subset=["efficiency"]).assign(
        pct=lambda d: d["efficiency"] * 100, x=lambda d: d["label"] + " · " + d["threads"].map(lambda t: f"{t:.0f} thr"))
    st.plotly_chart(charts.metric_bars(omp, "x", "pct", "OpenMP parallel efficiency (speedup / threads)", "%",
                                       text_fmt=".0f", note="Needs OpenMP and Sequential in the same run."),
                    use_container_width=True)
with tabs[4]:
    st.plotly_chart(charts.compute_vs_e2e(df, x="label"), use_container_width=True)
with tabs[5]:
    st.plotly_chart(charts.overhead_bars(df, x="label"), use_container_width=True)
with tabs[6]:
    st.plotly_chart(charts.memory_bars(df, x="label"), use_container_width=True)
with tabs[7]:
    corr = pd.DataFrame({"Configuration": df["config"], "Implementation": df["series"], "Status": df["status"],
                         "Valid": ["yes" if v is True else ("no" if v is False else "—") for v in df["valid"]],
                         "Max error / bound": [f"{v:.2e}" if v == v and v is not None else "—"
                                               for v in df["max_error_ratio"]],
                         "Message": df["message"]})
    st.dataframe(corr, hide_index=True, use_container_width=True)
