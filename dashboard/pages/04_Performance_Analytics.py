"""Performance Analytics: trends and data-driven observations from the session's results."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import charts
from ui import engine_state as es
from ui.analysis import all_observations
from ui.components import empty_state, observation, selector
from ui.history import flatten
from ui.styling import page_header
from ui.workload_config import WORKLOAD_ORDER, WORKLOADS

page_header("Performance Analytics", "What the measurements show",
            "Scaling, thread scalability, GPU transfer overhead and CPU/GPU crossover — computed from the "
            "experiments in this session. Observations are generated from your data; nothing here is "
            "pre-written as a result.")

history = es.history()
if not history:
    empty_state("Analytics need results. Run a few experiments first — sweeps over several sizes or thread "
                "counts give the most insight.", "pages/02_Experiment_Workspace.py", "Open the Experiment Workspace")
    st.stop()

df_all = flatten(history)
present = [w for w in WORKLOAD_ORDER if (df_all["workload"] == w).any()]
workload = selector("Workload", present, lambda k: WORKLOADS[k].title, key="an_workload",
                    default=present[0])
if workload is None:
    st.stop()
spec = WORKLOADS[workload]
order = [m.label for m in spec.modes]
df = df_all[df_all["workload"] == workload]
ok = df[df["status"] == "OK"]

n_sizes = ok["size"].nunique()
n_threads = ok[ok["mode"] == "openmp"]["threads"].nunique()
st.caption(f"{df['experiment_id'].nunique()} experiment(s), {len(df)} results, {n_sizes} distinct value(s) of "
           f"{spec.size_label}, {n_threads} OpenMP thread count(s). For CPU modes the compute time is the "
           f"whole computation; for CUDA modes the kernel time excludes transfers.")

# ------------------------------------------------------------ observations
st.markdown("### Observations")
obs = all_observations(df)
if obs:
    for o in obs:
        observation(o)
else:
    st.info("Not enough variation in the data for observations yet. Run sweeps (several sizes, thread counts, "
            "bins or datasets) with Sequential CPU included.")

# ------------------------------------------------------------ scaling
st.markdown("### Scaling with problem size")
c1, c2 = st.columns(2)
c1.plotly_chart(charts.scaling_lines(ok, "speedup", order, "End-to-end speedup vs " + spec.size_label, "×",
                                     spec.size_label), use_container_width=True)
c2.plotly_chart(charts.scaling_lines(ok, "throughput", order, "Throughput vs " + spec.size_label,
                                     spec.throughput_unit, spec.size_label), use_container_width=True)

# ------------------------------------------------------------ CPU
st.markdown("### CPU thread scalability")
st.plotly_chart(charts.efficiency_vs_threads(ok), use_container_width=True)
st.caption("Efficiency = speedup / threads. Ideal scaling follows the dashed line; shared memory bandwidth, "
           "SMT siblings and fork/join overhead pull real curves below it.")

# ------------------------------------------------------------ GPU
if ok["is_cuda"].astype(bool).any():
    st.markdown("### GPU: kernel-only vs end-to-end")
    c1, c2 = st.columns(2)
    gpu = ok[ok["is_cuda"].astype(bool)]
    kvse = pd.concat([
        gpu.assign(metric="kernel-only", value=gpu["kernel_speedup"]),
        gpu.assign(metric="end-to-end", value=gpu["speedup"]),
    ]).dropna(subset=["value"])
    if kvse["size"].nunique() >= 2:
        import plotly.graph_objects as go
        fig = go.Figure()
        for (mode_title, metric), part in kvse.groupby(["mode_title", "metric"]):
            part = part.groupby("size", as_index=False)["value"].median().sort_values("size")
            fig.add_scatter(x=part["size"], y=part["value"], mode="lines+markers", name=f"{mode_title} · {metric}",
                            line=dict(dash="dot" if metric == "end-to-end" else "solid"))
        fig.add_hline(y=1, line=dict(color=charts.MUTED, dash="dot", width=1))
        fig.update_layout(template=charts.TEMPLATE, title="Speedup: kernel-only (solid) vs end-to-end (dotted)",
                          xaxis_title=spec.size_label, yaxis_title="×", height=380)
        fig.update_xaxes(type="log")
        fig.update_yaxes(type="log")
        c1.plotly_chart(fig, use_container_width=True)
    else:
        c1.plotly_chart(charts.speedup_bars(ok[ok["size"] == ok["size"].max()]), use_container_width=True)
    c2.plotly_chart(charts.transfer_share(ok), use_container_width=True)
    st.caption("The gap between the two speedups is the cost of moving data over PCIe and launching kernels. "
               "Workloads with little arithmetic per byte (reduction, histogram) lose most of their kernel "
               "advantage there; compute-heavy ones (matrix multiplication, Monte Carlo) keep it.")

# ------------------------------------------------------------ workload-specific
if workload == "histogram" and ok["distribution"].nunique() >= 2:
    st.markdown("### Contention by distribution")
    st.plotly_chart(charts.category_bars(ok, "distribution", "compute_median_ms", order,
                                         "Compute / kernel time by distribution", "ms", log_y=True),
                    use_container_width=True)
if workload == "histogram" and ok["bins"].nunique() >= 2:
    st.plotly_chart(charts.category_bars(ok, "bins", "compute_median_ms", order,
                                         "Compute / kernel time by bin count", "ms", log_y=True),
                    use_container_width=True)
if workload == "sorting" and ok["distribution"].nunique() >= 2:
    st.markdown("### Data dependence")
    st.plotly_chart(charts.category_bars(ok, "distribution", "compute_median_ms", order,
                                         "Compute / kernel time by dataset", "ms", log_y=True),
                    use_container_width=True)
if workload == "monte_carlo":
    pts = (ok[ok["mode"] == ok["mode"].iloc[0]] if not ok.empty else ok)[["samples", "pi_estimate", "std_error",
                                                                            "abs_error"]]
    if not pts.dropna().empty:
        st.markdown("### Statistical accuracy")
        c1, c2 = st.columns(2)
        c1.plotly_chart(charts.mc_accuracy(pts.drop_duplicates("samples")), use_container_width=True)
        c2.plotly_chart(charts.mc_error(pts.drop_duplicates("samples")), use_container_width=True)
        st.caption("Accuracy depends on N and the seed only: every implementation evaluates the same samples "
                   "and returns the same estimate.")
