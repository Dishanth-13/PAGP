"""Rendering of experiment results (Streamlit)."""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from . import charts
from .components import badge, chips, fmt, fmt_bytes, metric_card
from .history import flatten
from .workload_config import WORKLOADS


def results_table(df: pd.DataFrame, unit: str, workload: str = "") -> pd.DataFrame:
    """Display table: strings, with '—' for anything not measured."""
    out = pd.DataFrame({
        "Algorithm": df["mode_title"],
        "Status": df["status"],
        "Validation": [("✔ valid" if v else "✘ INVALID") if s in ("OK", "VALIDATION_FAILED") else "not run"
                       for v, s in zip(df["valid"], df["status"])],
        "Threads": [fmt(t, ".0f") if not c else "GPU" for t, c in zip(df["threads"], df["is_cuda"])],
        "Compute / kernel median (ms)": [fmt(v, ".4g") for v in df["compute_median_ms"]],
        "Min (ms)": [fmt(v, ".4g") for v in df["compute_min_ms"]],
        "Std dev (ms)": [fmt(v, ".3g") for v in df["compute_stddev_ms"]],
        "H2D (ms)": [fmt(v, ".4g") for v in df["h2d_ms"]],
        "D2H (ms)": [fmt(v, ".4g") for v in df["d2h_ms"]],
        "End-to-end (ms)": [fmt(v, ".4g") for v in df["end_to_end_ms"]],
        "Speedup (e2e)": [fmt(v, ".2f", "×") for v in df["speedup"]],
        "Kernel speedup": [fmt(v, ".2f", "×") for v in df["kernel_speedup"]],
        "OpenMP efficiency": [fmt(v * 100 if v == v and v is not None else None, ".1f", "%") for v in df["efficiency"]],
        f"Throughput ({unit})": [fmt(v, ",.4g") for v in df["throughput"]],
        "Transfer overhead": [fmt(v * 100 if v == v and v is not None else None, ".1f", "%")
                              for v in df["transfer_overhead"]],
    })
    if workload == "popeval" or (workload == "" and df["population"].notna().any()):
        out.insert(1, "Variant", [v or "—" for v in df["variant"]])
        out["Table upload (ms, once)"] = [fmt(v, ".3g") for v in df["table_upload_ms"]]
        out["Block × grid"] = [f"{int(b)} × {int(g)}" if b == b and g == g and b is not None else "—"
                               for b, g in zip(df["block_size"], df["grid_size"])]
        out["Regs / thread"] = [fmt(v, ".0f") for v in df["regs_per_thread"]]
        out["Local (B)"] = [fmt(v, ".0f") for v in df["local_bytes"]]
        out["Max error / bound"] = [fmt(v, ".2e") for v in df["max_error_ratio"]]
        out["Host memory"] = [fmt_bytes(v) for v in df["host_bytes"]]
        out["Device memory"] = [fmt_bytes(v) for v in df["device_bytes"]]
    return out


def _cards(workload: str, run_df: pd.DataFrame, run: dict) -> None:
    spec = WORKLOADS[workload]
    ok = run_df[run_df["status"] == "OK"]
    cols = st.columns(4)
    with cols[0]:
        if not ok.empty and ok["end_to_end_ms"].notna().any():
            best = ok.loc[ok["end_to_end_ms"].idxmin()]
            metric_card("Fastest end-to-end", f"{best['end_to_end_ms']:.4g} ms", best["mode_title"], "blue")
        else:
            metric_card("Fastest end-to-end", "—", "no successful result", "warn")
    with cols[1]:
        sp = ok[ok["mode"] != "sequential"].dropna(subset=["speedup"])
        if not sp.empty:
            best = sp.loc[sp["speedup"].idxmax()]
            metric_card("Best speedup (e2e)", f"{best['speedup']:.2f}×", best["mode_title"], "cyan")
        else:
            metric_card("Best speedup (e2e)", "—", "needs Sequential in the run", "cyan")
    with cols[2]:
        n_valid = sum(1 for v in run_df["valid"] if v is True)
        n_run = int(run_df["status"].isin(["OK", "VALIDATION_FAILED"]).sum())
        metric_card("Correctness", f"{n_valid}/{n_run} valid", "checked against the reference",
                    "good" if n_valid == n_run and n_run else "bad")
    with cols[3]:
        extra = run.get("extra", {})
        if workload == "monte_carlo" and extra.get("pi_estimate") is not None:
            metric_card("π estimate", f"{extra['pi_estimate']:.8f}",
                        f"|err| {extra['abs_error']:.2e} · SE {extra['std_error']:.2e}", "violet")
        elif workload == "histogram" and extra.get("max_bin_share") is not None:
            metric_card("Fullest bin", f"{extra['max_bin_share']:.1%}", "share of all elements (contention)", "violet")
        elif workload == "reduction" and extra.get("reference_sum") is not None:
            metric_card("Reference sum", f"{extra['reference_sum']:.10g}", "compensated (Neumaier)", "violet")
        else:
            tp = ok.dropna(subset=["throughput"])
            if not tp.empty:
                best = tp.loc[tp["throughput"].idxmax()]
                metric_card(f"Peak throughput", f"{best['throughput']:,.4g} {spec.throughput_unit}",
                            best["mode_title"], "violet")
            else:
                metric_card("Peak throughput", "—", "", "violet")


def render_run(workload: str, record: dict, run_index: int, key: str) -> None:
    spec = WORKLOADS[workload]
    order = [m.label for m in spec.modes]
    run = record["runs"][run_index]
    if run.get("error"):
        st.error(f"This run failed: {run['error']}")
        return
    df = flatten([{**record, "runs": [run]}])
    _cards(workload, df, run)
    st.markdown("")
    for _, r in df[df["status"] != "OK"].iterrows():
        if r["status"] == "CUDA_UNAVAILABLE":
            st.warning(f"{r['mode_title']}: CUDA unavailable — not executed (no CPU fallback). {r['message']}")
        else:
            st.error(f"{r['mode_title']}: {r['status']} — {r['message']}")
    if workload == "popeval":
        _popeval_cards(df)
    st.dataframe(results_table(df, spec.throughput_unit, workload), hide_index=True, use_container_width=True)
    st.caption("CPU modes: *compute* = the whole computation. CUDA modes: *compute* = kernel only (CUDA events); "
               "*end-to-end* adds host↔device transfers. Speedup = T_sequential / T_end-to-end. "
               "'—' = not applicable or not measured.")

    tabs = ["Time breakdown", "Speedup", "Throughput"]
    if workload == "histogram":
        tabs.insert(0, "Distribution")
    if workload == "reduction":
        tabs.append("Accuracy")
    has_gpu = bool(df["is_cuda"].astype(bool).any() and df["status"].eq("OK").any())
    if has_gpu:
        tabs += ["Kernel vs end-to-end", "Transfer overhead"]
    if workload == "popeval":
        tabs.append("Memory")
    t = st.tabs(tabs)
    by_name = dict(zip(tabs, t))
    if has_gpu:
        with by_name["Kernel vs end-to-end"]:
            st.plotly_chart(charts.compute_vs_e2e(df), use_container_width=True, key=f"{key}_kve")
        with by_name["Transfer overhead"]:
            st.plotly_chart(charts.overhead_bars(df), use_container_width=True, key=f"{key}_ovh")
    if workload == "popeval":
        with by_name["Memory"]:
            st.plotly_chart(charts.memory_bars(df), use_container_width=True, key=f"{key}_mem")
            st.caption("Native memory estimate of each benchmark call, including the caller's buffers "
                       "(checked before the run; a mode that does not fit is not run).")
    i = 0
    if workload == "histogram":
        with t[i]:
            ex = run.get("extra", {})
            st.plotly_chart(charts.histogram_distribution(ex.get("counts", []), ex.get("value_range", [0, 1]),
                                                          f"Bin counts — {run['label']}"),
                            use_container_width=True, key=f"{key}_dist")
            if ex.get("out_of_range"):
                st.caption(f"{ex['out_of_range']:,} values were outside the range (counted separately).")
        i += 1
    with t[i]:
        st.plotly_chart(charts.time_breakdown(df, order, "Execution time — CPU compute vs GPU H2D + kernel + D2H"),
                        use_container_width=True, key=f"{key}_time")
    with t[i + 1]:
        st.plotly_chart(charts.speedup_bars(df), use_container_width=True, key=f"{key}_speed")
    with t[i + 2]:
        st.plotly_chart(charts.throughput_bars(df, spec.throughput_unit, order), use_container_width=True,
                        key=f"{key}_tput")
    if workload == "reduction":
        with t[i + 3]:
            st.plotly_chart(charts.reduction_accuracy(df), use_container_width=True, key=f"{key}_acc")
            ex = run.get("extra", {})
            st.caption(f"Reference sum {ex.get('reference_sum')!r}. Every mode must lie within the worst-case "
                       "summation error bound; different summation orders may differ in the last bits.")


def _popeval_cards(df: pd.DataFrame) -> None:
    ok = df[df["status"] == "OK"]
    gpu = ok[ok["is_cuda"].astype(bool)]
    if gpu.empty:
        return
    cols = st.columns(4)
    best = gpu.loc[gpu["compute_median_ms"].idxmin()]
    with cols[0]:
        metric_card("Fastest CUDA kernel", f"{best['compute_median_ms']:.4g} ms", best["variant"] or best["mode_title"],
                    "cyan")
    with cols[1]:
        ov = gpu.dropna(subset=["transfer_overhead"])
        metric_card("Transfer overhead", fmt(ov["transfer_overhead"].min() * 100 if not ov.empty else None, ".1f", "%")
                    + (f" – {ov['transfer_overhead'].max() * 100:.1f}%" if len(ov) > 1 else ""),
                    "share of end-to-end outside the kernels", "warn")
    with cols[2]:
        up = gpu.dropna(subset=["table_upload_ms"])
        metric_card("Resident-table upload", fmt(up["table_upload_ms"].min() if not up.empty else None, ".3g", " ms"),
                    "one-time, excluded from end-to-end" if not up.empty else "tables re-uploaded every run",
                    "violet")
    with cols[3]:
        rg = gpu.dropna(subset=["regs_per_thread"])
        spill = rg["local_bytes"].fillna(0).max() if not rg.empty else None
        metric_card("Registers / thread", " / ".join(f"{int(v)}" for v in rg["regs_per_thread"]) or "—",
                    ("no spills" if spill == 0 else f"{spill:.0f} B local memory") if spill is not None else "",
                    "good" if spill == 0 else "bad")
    st.markdown("")


def render_sweep(workload: str, record: dict, key: str) -> None:
    """Charts across the runs of one experiment (sizes, bins, distributions, threads)."""
    spec = WORKLOADS[workload]
    order = [m.label for m in spec.modes]
    df = flatten([record])
    if df.empty:
        return
    xt = spec.size_label
    panels: list[tuple[str, object]] = []
    if df["size"].nunique() >= 2:
        panels += [
            ("Time vs size", charts.scaling_lines(df, "end_to_end_ms", order, "End-to-end time vs " + xt, "ms", xt)),
            ("Speedup vs size", charts.scaling_lines(df, "speedup", order, "End-to-end speedup vs " + xt, "×", xt)),
            ("Throughput vs size", charts.scaling_lines(df, "throughput", order,
                                                        f"Throughput vs {xt}", spec.throughput_unit, xt)),
        ]
        if df["is_cuda"].astype(bool).any():
            panels.append(("Transfer overhead", charts.transfer_share(df)))
    if workload == "histogram":
        if df["bins"].nunique() >= 2:
            panels.append(("Bin-count comparison", charts.category_bars(
                df, "bins", "compute_median_ms", order, "Compute / kernel time by bin count", "ms")))
        if df["distribution"].nunique() >= 2:
            panels.append(("Distribution & contention", charts.category_bars(
                df, "distribution", "compute_median_ms", order, "Compute / kernel time by distribution", "ms",
                log_y=True)))
    if workload == "sorting" and df["distribution"].nunique() >= 2:
        panels.append(("Dataset comparison", charts.category_bars(
            df, "distribution", "end_to_end_ms", order, "End-to-end time by dataset", "ms", log_y=True)))
        panels.append(("Speedup by dataset", charts.category_bars(
            df, "distribution", "speedup", order, "End-to-end speedup by dataset", "×", log_y=True)))
    if workload == "monte_carlo":
        pts = pd.DataFrame([{"samples": r["params"]["samples"], **{k: r["extra"].get(k) for k in
                             ("pi_estimate", "std_error", "abs_error")}} for r in record["runs"] if not r.get("error")])
        if not pts.empty:
            panels.append(("Accuracy vs N", charts.mc_accuracy(pts.drop_duplicates("samples"))))
            panels.append(("Error vs SE", charts.mc_error(pts.drop_duplicates("samples"))))
    if workload == "popeval" and df["population"].nunique() >= 2:
        panels.append(("Population size", charts.category_bars(
            df, "population", "compute_median_ms", order, "Compute / kernel time by population size P", "ms",
            log_y=True)))
    if df[df["mode"] == "openmp"]["threads"].nunique() >= 2:   # OpenMP thread sweep only
        panels.append(("Thread scaling", charts.efficiency_vs_threads(df)))
    if not panels:
        return
    st.markdown("### Across runs")
    tabs = st.tabs([p[0] for p in panels])
    for tab, (name, fig) in zip(tabs, panels):
        with tab:
            st.plotly_chart(fig, use_container_width=True, key=f"{key}_sw_{name}")


def render_experiment(record: dict, key: str) -> None:
    workload = record["workload"]
    status_kind = {"ok": "ok", "partial": "warn", "failed": "bad"}[record["status"]]
    st.markdown(
        badge(record["id"], "info") + badge(record["status"].upper(), status_kind) +
        f" &nbsp;<span style='color:var(--muted)'>{record['created']} · {record['duration_s']:.1f} s · "
        f"seed {record['seed']} · {record['repetitions']} repetitions"
        f"{' · warm-up ' + str(record['warmup']) if record['warmup'] is not None else ' · default warm-up'}</span>",
        unsafe_allow_html=True)
    spec = WORKLOADS[workload]
    st.markdown("**Algorithms** " + chips([spec.mode_by_label(m).title for m in record["modes"]]),
                unsafe_allow_html=True)
    for w in record.get("warnings", []):
        st.caption(f"⚠ {w}")
    for err in record.get("errors", []):
        st.error(err)

    runs = record["runs"]
    if len(runs) > 1:
        labels = [f"{i + 1}. {r['label']}" + ("  (failed)" if r.get("error") else "") for i, r in enumerate(runs)]
        idx = st.selectbox("Run", range(len(runs)), format_func=lambda i: labels[i], key=f"{key}_runsel")
    else:
        idx = 0
        st.markdown("**Configuration** " + chips([runs[0]["label"]]), unsafe_allow_html=True)
    render_run(workload, record, idx, key=f"{key}_r{idx}")
    if len(runs) > 1:
        render_sweep(workload, record, key=key)
