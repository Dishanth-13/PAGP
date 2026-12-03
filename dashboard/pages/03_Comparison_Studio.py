"""Comparison Studio: compare runs from previous experiments."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import charts
from ui import engine_state as es
from ui.components import empty_state, selector
from ui.history import config_differences, filter_history, flatten, runs_for
from ui.results import results_table
from ui.styling import page_header
from ui.workload_config import WORKLOAD_ORDER, WORKLOADS

page_header("Comparison Studio", "Compare experiments",
            "Pick a workload, then the experiments, configurations and implementations to compare. "
            "Differences in configuration are flagged so that unlike runs are not compared silently.")

history = es.history()
if not history:
    empty_state("No experiments to compare yet.", "pages/02_Experiment_Workspace.py", "Run an experiment")
    st.stop()

available = [w for w in WORKLOAD_ORDER if filter_history(history, w)]
preselect = st.session_state.pop("compare_preselect", None)   # set by Experiment History
default_w = preselect["workload"] if preselect else available[0]
workload = selector("Workload", available, lambda k: WORKLOADS[k].title, key="cmp_workload",
                    default=default_w)
if workload is None:
    st.stop()
spec = WORKLOADS[workload]
order = [m.label for m in spec.modes]
exps = filter_history(history, workload)

c1, c2 = st.columns([1.2, 1])
labels = {e["id"]: f"{e['id']} · {e['created'][11:]} · {len(e['runs'])} run(s)" for e in exps}
default_ids = [i for i in (preselect or {}).get("ids", []) if i in labels] or [exps[-1]["id"]]
chosen = c1.multiselect("Experiments", list(labels), default=default_ids, format_func=lambda i: labels[i],
                        key=f"cmp_exps_{workload}")
if not chosen:
    st.info("Select at least one experiment.")
    st.stop()
runs = runs_for(history, chosen)
run_keys = [f"{r['experiment_id']} · {r['label']}" for r in runs]
picked = c1.multiselect("Configurations", run_keys, default=run_keys[: min(len(run_keys), 6)],
                        key=f"cmp_runs_{workload}_{'-'.join(chosen)}")
modes_present = [m for m in order if any(row["mode"] == m for r in runs for row in r["rows"])]
mode_pick = c2.pills("Implementations", modes_present, selection_mode="multi", default=modes_present,
                     format_func=lambda l: spec.mode_by_label(l).title, key=f"cmp_modes_{workload}")
if not picked or not mode_pick:
    st.info("Select at least one configuration and one implementation.")
    st.stop()

sel_runs = [r for r, k in zip(runs, run_keys) if k in picked]
diffs = config_differences(sel_runs, workload)
with c2:
    if diffs:
        st.warning("Configurations differ in: " + "; ".join(f"**{k}** ({', '.join(v)})" for k, v in diffs.items()) +
                   ". Times are only directly comparable for identical inputs; speedups are each relative to "
                   "the sequential result of their own run.")
    else:
        st.success("All selected runs used identical configurations (same inputs, seed and repetitions).")

# Flat table restricted to the selection, with a 'config' column for grouping.
records = []
for e in history:
    if e["id"] not in chosen:
        continue
    keep = [r for r in e["runs"] if f"{e['id']} · {r['label']}" in picked]
    if keep:
        records.append({**e, "runs": keep})
df = flatten(records)
df = df[df["mode"].isin(mode_pick)].assign(config=lambda d: d["experiment_id"] + " · " + d["run"])

st.markdown("### Comparison table")
table = results_table(df, spec.throughput_unit)
table.insert(0, "Configuration", df["config"].values)
st.dataframe(table, hide_index=True, use_container_width=True)

tabs = st.tabs(["Execution time", "Speedup", "OpenMP efficiency", "CUDA kernel vs end-to-end", "Correctness"])
with tabs[0]:
    st.plotly_chart(charts.category_bars(df, "config", "end_to_end_ms", order, "End-to-end time (median)",
                                         "ms", log_y=df["end_to_end_ms"].max() / max(df["end_to_end_ms"].min(), 1e-9) > 50)
                    if df["config"].nunique() > 1 else charts.time_breakdown(df, order),
                    use_container_width=True)
with tabs[1]:
    if df["config"].nunique() > 1:
        st.plotly_chart(charts.category_bars(df[df["mode"] != "sequential"], "config", "speedup", order,
                                             "End-to-end speedup vs sequential (per run)", "×"),
                        use_container_width=True)
    else:
        st.plotly_chart(charts.speedup_bars(df), use_container_width=True)
with tabs[2]:
    omp = df[(df["mode"] == "openmp")].dropna(subset=["efficiency"])
    if omp.empty:
        st.info("No OpenMP efficiency in the selection (needs OpenMP and Sequential in the same run).")
    else:
        fig = go.Figure(go.Bar(x=omp["config"], y=omp["efficiency"] * 100, marker_color="#4C8DFF",
                               text=[f"{v:.0%} · {int(t)} thr" for v, t in zip(omp["efficiency"], omp["threads"])],
                               textposition="outside"))
        fig.update_layout(template=charts.TEMPLATE, title="OpenMP parallel efficiency (speedup / threads)",
                          yaxis_title="%", height=360)
        st.plotly_chart(fig, use_container_width=True)
with tabs[3]:
    gpu = df[df["is_cuda"].astype(bool)].dropna(subset=["compute_median_ms", "end_to_end_ms"])
    if gpu.empty:
        st.info("No CUDA results in the selection.")
    else:
        fig = go.Figure()
        xs = gpu["config"] + " · " + gpu["mode_title"]
        fig.add_bar(name="kernel only", x=xs, y=gpu["compute_median_ms"], marker_color="#22D3EE")
        fig.add_bar(name="end-to-end", x=xs, y=gpu["end_to_end_ms"], marker_color="#A78BFA")
        fig.update_layout(template=charts.TEMPLATE, barmode="group", height=380, yaxis_title="ms (median)",
                          title="CUDA kernel-only vs end-to-end time")
        st.plotly_chart(fig, use_container_width=True)
with tabs[4]:
    corr = pd.DataFrame({"Configuration": df["config"], "Algorithm": df["mode_title"], "Status": df["status"],
                         "Valid": ["yes" if v is True else ("no" if v is False else "—") for v in df["valid"]],
                         "Message": df["message"]})
    st.dataframe(corr, hide_index=True, use_container_width=True)
