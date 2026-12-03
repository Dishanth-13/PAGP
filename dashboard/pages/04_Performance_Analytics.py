"""Performance Analytics: scaling, CPU, GPU and CUDA-optimization analysis from measured data."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import analysis, charts, driver_runs
from ui import engine_state as es
from ui.components import empty_state, metric_card, observation, selector
from ui.history import flatten
from ui.styling import page_header, section
from ui.workload_config import WORKLOAD_ORDER, WORKLOADS

page_header("Performance Analytics", "What the measurements show",
            "Scaling, CPU thread scalability, GPU transfer costs and the CUDA optimization study — computed "
            "from this session's experiments and the Workload 6 experiment-driver records on disk. Every "
            "observation is generated from the data and quotes the measurements it rests on.")

history = es.history()
runs_on_disk = [r for r in driver_runs.list_runs() if r["kind"] != "smoke"]
if not history and not runs_on_disk:
    empty_state("Analytics need measurements. Run experiments in the workspace — sweeps over several sizes or "
                "thread counts give the most insight — or run the Workload 6 experiment driver.",
                "pages/02_Experiment_Workspace.py", "Open the Experiment Workspace", title="No data yet")
    st.stop()

df_all = flatten(history)
present = [w for w in WORKLOAD_ORDER if (df_all["workload"] == w).any() or (w == "popeval" and runs_on_disk)]
workload = selector("Workload", present, lambda k: WORKLOADS[k].title, key="an_workload", default=present[0])
spec = WORKLOADS[workload]
order = [m.label for m in spec.modes]
df = df_all[df_all["workload"] == workload]
ok = df[df["status"] == "OK"]

dd = pd.DataFrame()
if workload == "popeval" and runs_on_disk:
    with st.expander("Experiment-driver runs included", expanded=False):
        labels = {r["run_id"]: f"{r['run_id']} · {', '.join(r['groups'])} · {r['status']} · commit {r['commit']}"
                  + (" · DIRTY TREE" if r["dirty_tree"] else "") for r in runs_on_disk}
        chosen = st.multiselect("Driver runs (results/popeval/runs)", list(labels), default=list(labels),
                                format_func=lambda i: labels[i], key="an_driver_runs")
        st.caption("Only records with status *completed* (validated) enter the charts. Smoke runs are "
                   "correctness-only and are never used for performance.")
    dd = driver_runs.all_records([r for r in runs_on_disk if r["run_id"] in chosen])
ddc = driver_runs.completed(dd)

c = st.columns(4)
with c[0]:
    metric_card("Session results", f"{len(df)}", f"{df['experiment_id'].nunique()} experiment(s)", "blue")
with c[1]:
    metric_card("Problem sizes", f"{ok['size'].nunique()}", f"distinct {spec.size_label}", "violet")
with c[2]:
    metric_card("OpenMP thread counts", f"{ok[ok['mode'] == 'openmp']['threads'].nunique()}", "in valid results",
                "accent")
with c[3]:
    if workload == "popeval":
        metric_card("Driver records", f"{len(ddc)}", f"completed, from {dd['run_id'].nunique() if not dd.empty else 0}"
                    " run(s)", "cyan")
    else:
        metric_card("CUDA results", f"{int(ok['is_cuda'].astype(bool).sum())}", "valid kernel measurements", "cyan")

# ------------------------------------------------------------ findings
section("Findings", "01")
obs = analysis.all_observations(df) + (analysis.driver_observations(dd) if workload == "popeval" else [])
if obs:
    for o in obs:
        observation(o)
need = analysis.missing_experiments(df_all, workload, dd if workload == "popeval" else None)
if need:
    with st.container(border=True):
        st.markdown("**Data needed for the remaining analyses**")
        for n in need:
            st.markdown(f"- {n}")
if not obs and not need:
    st.info("No observation is supported by the current data.")

# ------------------------------------------------------------ scaling
section("Scaling with problem size", "02")
xt = spec.size_label
t1, t2, t3 = st.tabs(["Speedup", "Throughput", "Execution time"])
with t1:
    st.plotly_chart(charts.scaling_lines(ok, "speedup", order, f"End-to-end speedup vs {xt}", "×", xt),
                    use_container_width=True)
with t2:
    st.plotly_chart(charts.scaling_lines(ok, "throughput", order, f"Throughput vs {xt}", spec.throughput_unit, xt),
                    use_container_width=True)
with t3:
    st.plotly_chart(charts.scaling_lines(ok, "end_to_end_ms", order, f"End-to-end time vs {xt}", "ms", xt),
                    use_container_width=True)

# ------------------------------------------------------------ CPU
section("CPU analysis", "03")
c1, c2 = st.columns(2)
c1.plotly_chart(charts.efficiency_vs_threads(ok, "OpenMP speedup and efficiency vs threads"),
                use_container_width=True)
sched = pd.DataFrame()
if workload == "popeval":
    e2 = driver_runs.completed(dd, "E2")
    if not e2.empty:
        sched = e2.assign(strategy=e2["omp_strategy"].map({1: "population", 2: "item"}),
                          schedule=e2["omp_schedule"].map({1: "static", 2: "dynamic"}))
    elif not ok.empty:
        s = ok[ok["mode"] == "openmp"].dropna(subset=["omp_schedule", "threads"])
        if not s.empty:
            sched = pd.DataFrame({"strategy": s["omp_strategy"].map({1: "population", 2: "item"}),
                                  "schedule": s["omp_schedule"].map({1: "static", 2: "dynamic"}),
                                  "threads_used": s["threads"], "compute_median_ms": s["compute_median_ms"],
                                  "n_items": s["n"], "population": s["population"]})
if not sched.empty and sched["schedule"].nunique() >= 1 and sched["threads_used"].nunique() >= 2:
    fig = go.Figure()
    for i, ((cell_n, cell_p, strat, sch), part) in enumerate(
            sched.groupby(["n_items", "population", "strategy", "schedule"])):
        part = part.groupby("threads_used", as_index=False)["compute_median_ms"].median().sort_values("threads_used")
        fig.add_scatter(x=part["threads_used"], y=part["compute_median_ms"], mode="lines+markers",
                        name=f"N={cell_n:,.0f} P={cell_p:,.0f} · {strat}/{sch}",
                        line=dict(color=charts.SERIES[i % len(charts.SERIES)],
                                  dash="dot" if sch == "dynamic" else "solid"))
    fig.update_layout(template=charts.TEMPLATE, title="OpenMP strategy × schedule (solid static, dotted dynamic)",
                      xaxis_title="threads", yaxis_title="compute ms (median)", height=400)
    fig.update_yaxes(type="log")
    c2.plotly_chart(fig, use_container_width=True)
else:
    c2.plotly_chart(charts._empty("Static vs dynamic scheduling",
                                  "Needs OpenMP results with ≥ 2 thread counts and schedule information "
                                  "(population fitness: workspace runs or driver group E2)."),
                    use_container_width=True)

# ------------------------------------------------------------ GPU
section("GPU analysis", "04")
gpu = ok[ok["is_cuda"].astype(bool)]
if gpu.empty and ddc.empty:
    st.info("No CUDA results for this workload yet" + ("" if es.environment().cuda_available
                                                       else " (CUDA is unavailable on this machine)") + ".")
else:
    c1, c2 = st.columns(2)
    kvse = pd.concat([gpu.assign(metric="kernel-only", value=gpu["kernel_speedup"]),
                      gpu.assign(metric="end-to-end", value=gpu["speedup"])]).dropna(subset=["value"])
    if kvse["size"].nunique() >= 2:
        fig = go.Figure()
        for i, ((mode_title, metric), part) in enumerate(kvse.groupby(["mode_title", "metric"])):
            part = part.groupby("size", as_index=False)["value"].median().sort_values("size")
            fig.add_scatter(x=part["size"], y=part["value"], mode="lines+markers", name=f"{mode_title} · {metric}",
                            line=dict(dash="dot" if metric == "end-to-end" else "solid"))
        fig.add_hline(y=1, line=dict(color=charts.MUTED, dash="dot", width=1),
                      annotation_text="sequential CPU", annotation_font_color=charts.MUTED)
        fig.update_layout(template=charts.TEMPLATE, title="GPU vs CPU crossover: kernel (solid) / end-to-end (dotted)",
                          xaxis_title=xt, yaxis_title="speedup ×", height=380)
        fig.update_xaxes(type="log")
        fig.update_yaxes(type="log")
        c1.plotly_chart(fig, use_container_width=True)
    else:
        c1.plotly_chart(charts.compute_vs_e2e(gpu.assign(lbl=gpu["run"] + " · " + gpu["mode_title"]), x="lbl"),
                        use_container_width=True)
    c2.plotly_chart(charts.transfer_share(ok), use_container_width=True)
    # H2D / kernel / D2H breakdown
    src = gpu.assign(lbl=gpu["experiment_id"] + " · " + gpu["run"] + " · " + gpu["mode_title"])[
        ["lbl", "h2d_ms", "compute_median_ms", "d2h_ms"]]
    if workload == "popeval" and not ddc.empty:
        dg = ddc[ddc["mode_label"].isin(["cuda_basic", "cuda_optimized"])]
        src = pd.concat([src, pd.DataFrame({"lbl": dg["group"] + " · " + dg["label"] + " (N=" + dg["n_items"].map("{:,.0f}".format)
                                            + ", P=" + dg["population"].map("{:,.0f}".format) + ")",
                                            "h2d_ms": dg["h2d_median_ms"],
                                            "compute_median_ms": dg["compute_median_ms"],
                                            "d2h_ms": dg["d2h_median_ms"]})])
    src = src.dropna(subset=["compute_median_ms"])
    if not src.empty:
        fig = go.Figure()
        for name, col, colr in (("H2D", "h2d_ms", charts.SEGMENT_COLORS["H2D"]),
                                ("kernel", "compute_median_ms", charts.CYAN),
                                ("D2H", "d2h_ms", charts.SEGMENT_COLORS["D2H"])):
            fig.add_bar(name=name, x=src["lbl"], y=src[col], marker_color=colr)
        fig.update_layout(template=charts.TEMPLATE, barmode="stack", height=420,
                          title="End-to-end breakdown: H2D + kernel + D2H (medians)", yaxis_title="ms")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Each bar is labelled with its own configuration; bars of different inputs are not "
                   "equivalent workloads. For Optimized CUDA with resident tables the one-time table upload is "
                   "reported separately (not part of end-to-end).")

# ------------------------------------------------------------ CUDA optimization (W6)
if workload == "popeval":
    section("CUDA optimization analysis — Population Fitness Evaluation", "05")
    if ddc.empty:
        empty_state("The optimization study comes from the experiment driver. Run, for example:\n"
                    "python -m engine.popeval_experiments --group E3a E3b E3c E4",
                    title="No completed driver records")
    else:
        e3a = driver_runs.completed(dd, "E3a")
        e3b = driver_runs.completed(dd, "E3b")
        e3c = driver_runs.completed(dd, "E3c")
        e4 = driver_runs.completed(dd, "E4")
        tabs = st.tabs(["S0–S6 ablation", "Switch effects", "Leave-one-out", "Candidate tile", "Block size",
                        "Registers & spills", "Resident vs re-uploaded"])
        with tabs[0]:
            st.plotly_chart(charts.ablation_chart(e3a), use_container_width=True)
            st.caption("S0 = mode 2's switches through the mode 3 code path; then S1 resident tables, S2 uint8 genes, "
                       "S3 SoA, S4 warp shuffle, S5 tile T (chosen from E3c), S6 FP64 atomics. Whiskers: IQR.")
        with tabs[1]:
            if e3a["stage"].nunique() >= 2:
                a = e3a.assign(o=e3a["stage"].str[1].astype(int)).sort_values("o")
                names = {"S1": "resident tables", "S2": "1-byte genes", "S3": "SoA layout",
                         "S4": "warp-shuffle block reduction", "S5": "candidate tiling", "S6": "FP64 atomic final reduction"}
                rows = []
                for prev, cur in zip(a.itertuples(), list(a.itertuples())[1:]):
                    rows.append({"Step": f"{prev.stage} → {cur.stage}", "Switch": names.get(cur.stage, ""),
                                 "Kernel before (ms)": prev.compute_median_ms, "Kernel after (ms)": cur.compute_median_ms,
                                 "Kernel ×": prev.compute_median_ms / cur.compute_median_ms,
                                 "E2E before (ms)": prev.end_to_end_median_ms, "E2E after (ms)": cur.end_to_end_median_ms,
                                 "E2E ×": prev.end_to_end_median_ms / cur.end_to_end_median_ms})
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                             column_config={k: st.column_config.NumberColumn(format="%.3f") for k in
                                            ("Kernel before (ms)", "Kernel after (ms)", "E2E before (ms)",
                                             "E2E after (ms)")} |
                             {k: st.column_config.NumberColumn(format="%.2f×") for k in ("Kernel ×", "E2E ×")})
                st.caption("Each row isolates one switch (layout, gene width, reduction strategy, tables) as the "
                           "difference between consecutive cumulative stages.")
            else:
                empty_state("Needs driver group E3a.", title="No ablation data")
        with tabs[2]:
            st.plotly_chart(charts.metric_bars(e3b, "label", "compute_median_ms",
                                               "E3b — S5 with one switch removed", "compute ms (median)",
                                               note="Run driver group E3b."), use_container_width=True)
        with tabs[3]:
            st.plotly_chart(charts.tile_block_chart(e3c), use_container_width=True)
        with tabs[4]:
            st.plotly_chart(charts.metric_bars(e4.sort_values("block_size").assign(b=lambda d: "block " +
                                                                                  d["block_size"].map("{:.0f}".format)),
                                               "b", "compute_median_ms", "E4 — Optimized CUDA defaults by block size",
                                               "compute ms (median)", note="Run driver group E4."),
                            use_container_width=True)
        with tabs[5]:
            cud = ddc[ddc["mode_label"].isin(["cuda_basic", "cuda_optimized"])]
            st.plotly_chart(charts.registers_chart(cud.assign(label=cud["group"] + " · " + cud["label"])),
                            use_container_width=True)
        with tabs[6]:
            tab = ddc[ddc["mode_label"] == "cuda_optimized"].dropna(subset=["tables"])
            sess = ok[(ok["mode"] == "cuda_optimized")].dropna(subset=["tables"])
            if tab["tables"].nunique() >= 2 or sess["tables"].nunique() >= 2:
                rows = pd.concat([
                    pd.DataFrame({"source": "driver " + tab["group"] + " · " + tab["label"],
                                  "tables": tab["tables"], "h2d": tab["h2d_median_ms"],
                                  "e2e": tab["end_to_end_median_ms"], "upload": tab["table_upload_ms"]}),
                    pd.DataFrame({"source": "session " + sess["experiment_id"] + " · " + sess["run"],
                                  "tables": sess["tables"], "h2d": sess["h2d_ms"], "e2e": sess["end_to_end_ms"],
                                  "upload": sess["table_upload_ms"]})])
                rows["tables"] = rows["tables"].map({1: "resident", 2: "re-uploaded"})
                st.dataframe(rows, hide_index=True, use_container_width=True)
            else:
                empty_state("Needs Optimized CUDA results with both resident and re-uploaded tables (E3a S0 vs S1, "
                            "E3b 'without S1', or two workspace runs with the Tables switch changed).",
                            title="No resident vs re-uploaded pair")

# ------------------------------------------------------------ workload-specific
if workload == "histogram" and ok["distribution"].nunique() >= 2:
    section("Contention by distribution", "05")
    st.plotly_chart(charts.category_bars(ok, "distribution", "compute_median_ms", order,
                                         "Compute / kernel time by distribution", "ms", log_y=True),
                    use_container_width=True)
if workload == "sorting" and ok["distribution"].nunique() >= 2:
    section("Data dependence", "05")
    st.plotly_chart(charts.category_bars(ok, "distribution", "compute_median_ms", order,
                                         "Compute / kernel time by dataset", "ms", log_y=True),
                    use_container_width=True)
if workload == "monte_carlo" and not ok.empty:
    pts = ok[ok["mode"] == ok["mode"].iloc[0]][["samples", "pi_estimate", "std_error", "abs_error"]]
    if not pts.dropna().empty:
        section("Statistical accuracy", "05")
        c1, c2 = st.columns(2)
        c1.plotly_chart(charts.mc_accuracy(pts.drop_duplicates("samples")), use_container_width=True)
        c2.plotly_chart(charts.mc_error(pts.drop_duplicates("samples")), use_container_width=True)
