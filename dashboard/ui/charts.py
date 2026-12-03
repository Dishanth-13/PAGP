"""Plotly figure builders (pure: DataFrame in, Figure out).

All charts read the flat results table produced by history.flatten(); a
missing value (NaN) is simply not drawn - never plotted as zero.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

# ------------------------------------------------------------------ palette
# Design system (styling.py uses the same values).
BG = "rgba(0,0,0,0)"
SURFACE = "#111824"
BORDER = "#263345"
GRID = "rgba(148,163,184,0.09)"
AXIS = "#263345"
TEXT = "#E8EEF7"
MUTED = "#94A3B8"
BLUE = "#4C8DFF"
CYAN = "#22D3EE"
GOOD = "#34D399"
WARN = "#FBBF24"
BAD = "#F87171"
VIOLET = "#A78BFA"
# One colour per execution-mode position (sequential, OpenMP, CUDA basic, CUDA optimized)
MODE_COLORS = ["#94A3B8", BLUE, CYAN, VIOLET]
SEGMENT_COLORS = {"H2D": "#3B4B63", "Kernel": CYAN, "D2H": "#5B6B82", "Compute": BLUE}
SERIES = [BLUE, CYAN, VIOLET, GOOD, WARN, "#F472B6", "#94A3B8"]
ACCENT = CYAN

_template = go.layout.Template()
_template.layout = go.Layout(
    paper_bgcolor=BG, plot_bgcolor=BG,
    font=dict(family="Inter, Geist, 'Segoe UI', system-ui, sans-serif", color=TEXT, size=12.5),
    title=dict(font=dict(size=14, color=TEXT), x=0.0, xanchor="left", y=0.97),
    colorway=SERIES,
    xaxis=dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=GRID, tickcolor=AXIS, ticks="outside",
               tickfont=dict(color=MUTED), title=dict(font=dict(color=MUTED, size=12))),
    yaxis=dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=GRID, tickcolor=AXIS,
               tickfont=dict(color=MUTED), title=dict(font=dict(color=MUTED, size=12))),
    # Legend below the plot so it never collides with the title.
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="top", y=-0.18, x=0,
                font=dict(size=11.5, color=MUTED)),
    margin=dict(l=8, r=8, t=44, b=8),
    hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font=dict(color=TEXT, size=12)),
    bargap=0.3,
)
pio.templates["pcl_dark"] = _template
TEMPLATE = "pcl_dark"


def mode_color(mode_label: str, mode_order: list[str]) -> str:
    try:
        return MODE_COLORS[mode_order.index(mode_label) % len(MODE_COLORS)]
    except ValueError:
        return ACCENT


def _empty(title: str, note: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=note, showarrow=False, font=dict(color=MUTED, size=12.5), x=0.5, y=0.5,
                       xref="paper", yref="paper")
    fig.update_layout(template=TEMPLATE, title=title, height=260,
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


def _ok(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"].isin(["OK", "VALIDATION_FAILED"])]


# ----------------------------------------------------------- single run
def time_breakdown(run_df: pd.DataFrame, mode_order: list[str], title: str = "Execution time") -> go.Figure:
    """CPU modes: one bar (compute). CUDA modes: stacked H2D + kernel + D2H.
    The end-to-end median is written above each bar."""
    df = _ok(run_df)
    if df.empty:
        return _empty(title, "No successful results to plot.")
    fig = go.Figure()
    x = df["mode_title"].tolist()
    cpu = df[~df["is_cuda"].astype(bool)]
    gpu = df[df["is_cuda"].astype(bool)]
    if not cpu.empty:
        fig.add_bar(name="CPU compute", x=cpu["mode_title"], y=cpu["compute_median_ms"],
                    marker_color=[mode_color(m, mode_order) for m in cpu["mode"]],
                    error_y=dict(type="data", array=cpu["compute_stddev_ms"], color=MUTED, thickness=1),
                    hovertemplate="%{x}<br>median %{y:.4g} ms<extra></extra>")
    if not gpu.empty:
        for seg, col in (("H2D", "h2d_ms"), ("Kernel", "compute_median_ms"), ("D2H", "d2h_ms")):
            vals = gpu[col]
            if vals.notna().any():
                fig.add_bar(name=f"GPU {seg}" if seg != "Kernel" else "GPU kernel", x=gpu["mode_title"], y=vals,
                            marker_color=SEGMENT_COLORS[seg],
                            hovertemplate="%{x}<br>" + seg + " %{y:.4g} ms<extra></extra>")
    fig.update_layout(barmode="stack")
    for _, r in df.iterrows():
        if pd.notna(r["end_to_end_ms"]):
            fig.add_annotation(x=r["mode_title"], y=r["end_to_end_ms"], text=f"{r['end_to_end_ms']:.3g} ms",
                               showarrow=False, yshift=12, font=dict(size=11, color=TEXT))
    fig.update_layout(template=TEMPLATE, title=title, height=360, yaxis_title="time (ms, median)",
                      xaxis=dict(categoryorder="array", categoryarray=x))
    return fig


def speedup_bars(run_df: pd.DataFrame, title: str = "Speedup vs sequential CPU") -> go.Figure:
    df = _ok(run_df)
    df = df[df["mode"] != "sequential"]
    if df.empty or df["speedup"].isna().all():
        return _empty(title, "Speedup needs Sequential CPU in the same run.")
    fig = go.Figure()
    fig.add_bar(name="end-to-end speedup", x=df["mode_title"], y=df["speedup"], marker_color="#4C8DFF",
                text=[f"{v:.2f}×" if pd.notna(v) else "" for v in df["speedup"]], textposition="outside",
                hovertemplate="%{x}<br>%{y:.3g}× (end-to-end)<extra></extra>")
    if df["kernel_speedup"].notna().any():
        fig.add_bar(name="kernel-only speedup (CUDA)", x=df["mode_title"], y=df["kernel_speedup"],
                    marker_color=VIOLET,
                    text=[f"{v:.2f}×" if pd.notna(v) else "" for v in df["kernel_speedup"]],
                    textposition="outside", hovertemplate="%{x}<br>%{y:.3g}× (kernel only)<extra></extra>")
    fig.add_hline(y=1, line=dict(color=MUTED, dash="dot", width=1))
    fig.update_layout(template=TEMPLATE, title=title, height=360, barmode="group", yaxis_title="× faster")
    if df["speedup"].max(skipna=True) > 30:
        fig.update_yaxes(type="log")
    return fig


def throughput_bars(run_df: pd.DataFrame, unit: str, mode_order: list[str],
                    title: str = "Throughput") -> go.Figure:
    df = _ok(run_df)
    df = df[df["throughput"].notna()]
    if df.empty:
        return _empty(title, "Throughput not available.")
    fig = go.Figure(go.Bar(x=df["mode_title"], y=df["throughput"],
                           marker_color=[mode_color(m, mode_order) for m in df["mode"]],
                           text=[f"{v:,.4g}" for v in df["throughput"]], textposition="outside",
                           hovertemplate="%{x}<br>%{y:,.4g} " + unit + "<extra></extra>"))
    fig.update_layout(template=TEMPLATE, title=f"{title} ({unit}, compute / kernel time)", height=340,
                      yaxis_title=unit, showlegend=False)
    return fig


# ------------------------------------------------------------ sweeps
def scaling_lines(df: pd.DataFrame, y: str, mode_order: list[str], title: str, y_title: str,
                  x_title: str = "problem size", log_x: bool = True, log_y: bool = True) -> go.Figure:
    data = _ok(df)[["size", "mode", "mode_title", y]].dropna()
    if data.empty or data["size"].nunique() < 2:
        return _empty(title, "Needs at least two problem sizes in the selected results.")
    agg = data.groupby(["mode", "mode_title", "size"], as_index=False)[y].median()
    fig = go.Figure()
    for mode in [m for m in mode_order if m in set(agg["mode"])]:
        part = agg[agg["mode"] == mode].sort_values("size")
        fig.add_scatter(x=part["size"], y=part[y], mode="lines+markers", name=part["mode_title"].iloc[0],
                        line=dict(color=mode_color(mode, mode_order), width=2), marker=dict(size=7))
    fig.update_layout(template=TEMPLATE, title=title, height=380, xaxis_title=x_title, yaxis_title=y_title)
    if log_x:
        fig.update_xaxes(type="log")
    if log_y and (agg[y] > 0).all():
        fig.update_yaxes(type="log")
    if y in ("speedup", "kernel_speedup"):
        fig.add_hline(y=1, line=dict(color=MUTED, dash="dot", width=1))
    return fig


def category_bars(df: pd.DataFrame, category: str, y: str, mode_order: list[str], title: str,
                  y_title: str, log_y: bool = False) -> go.Figure:
    """Grouped bars of `y` per value of `category` (e.g. distribution, bins)."""
    data = _ok(df)[[category, "mode", "mode_title", y]].dropna()
    if data.empty or data[category].nunique() < 2:
        return _empty(title, f"Needs at least two values of '{category}' in the selected results.")
    agg = data.groupby([category, "mode", "mode_title"], as_index=False)[y].median()
    fig = go.Figure()
    for mode in [m for m in mode_order if m in set(agg["mode"])]:
        part = agg[agg["mode"] == mode]
        fig.add_bar(x=part[category].astype(str), y=part[y], name=part["mode_title"].iloc[0],
                    marker_color=mode_color(mode, mode_order))
    fig.update_layout(template=TEMPLATE, title=title, height=380, barmode="group", yaxis_title=y_title,
                      xaxis_title=category)
    if log_y:
        fig.update_yaxes(type="log")
    return fig


def efficiency_vs_threads(df: pd.DataFrame, title: str = "OpenMP scalability") -> go.Figure:
    data = _ok(df)
    data = data[(data["mode"] == "openmp")][["threads", "size", "run", "speedup", "efficiency"]].dropna()
    if data.empty or data["threads"].nunique() < 2:
        return _empty(title, "Needs OpenMP results at two or more thread counts (with Sequential in the run).")
    fig = go.Figure()
    for size, part in data.groupby("size"):
        part = part.groupby("threads", as_index=False)[["speedup", "efficiency"]].median().sort_values("threads")
        fig.add_scatter(x=part["threads"], y=part["speedup"], mode="lines+markers",
                        name=f"speedup, size {size:,.0f}", line=dict(width=2))
        fig.add_scatter(x=part["threads"], y=part["efficiency"] * 100, mode="lines+markers", yaxis="y2",
                        name=f"efficiency %, size {size:,.0f}", line=dict(width=1, dash="dot"))
    tmax = data["threads"].max()
    fig.add_scatter(x=[1, tmax], y=[1, tmax], mode="lines", name="ideal (linear)",
                    line=dict(color=MUTED, dash="dash", width=1))
    fig.update_layout(template=TEMPLATE, title=title, height=400, xaxis_title="OpenMP threads",
                      yaxis_title="speedup (×)",
                      yaxis2=dict(title="efficiency (%)", overlaying="y", side="right", range=[0, 110],
                                  gridcolor="rgba(0,0,0,0)", linecolor=AXIS))
    return fig


def transfer_share(df: pd.DataFrame, title: str = "GPU time spent outside the kernel") -> go.Figure:
    data = _ok(df)
    data = data[data["is_cuda"].astype(bool)][["size", "mode", "mode_title", "compute_median_ms",
                                                 "end_to_end_ms"]].dropna()
    if data.empty:
        return _empty(title, "No CUDA results.")
    data = data.assign(share=(1 - data["compute_median_ms"] / data["end_to_end_ms"]).clip(lower=0) * 100)
    agg = data.groupby(["mode_title", "size"], as_index=False)["share"].median()
    fig = go.Figure()
    for mt, part in agg.groupby("mode_title"):
        part = part.sort_values("size")
        fig.add_scatter(x=part["size"], y=part["share"], mode="lines+markers", name=mt)
    fig.update_layout(template=TEMPLATE, title=title, height=360, xaxis_title="problem size",
                      yaxis_title="% of end-to-end time (transfers + launch)", yaxis_range=[0, 105])
    if agg["size"].nunique() > 1:
        fig.update_xaxes(type="log")
    return fig


# --------------------------------------------------- workload-specific
def histogram_distribution(counts: list[int], value_range: list[int], title: str) -> go.Figure:
    if not counts:
        return _empty(title, "Bin counts not available.")
    bins = len(counts)
    lo, hi = value_range
    width = hi - lo + 1
    edges = [lo + -(-b * width // bins) for b in range(bins + 1)]
    centers = [(edges[b] + edges[b + 1] - 1) / 2 for b in range(bins)]
    fig = go.Figure(go.Bar(x=centers, y=counts, marker_color="#4C8DFF", marker_line_width=0,
                           customdata=np.stack([edges[:-1], [e - 1 for e in edges[1:]]], axis=1),
                           hovertemplate="values %{customdata[0]:,}–%{customdata[1]:,}<br>count %{y:,}<extra></extra>"))
    fig.update_layout(template=TEMPLATE, title=title, height=340, bargap=0.02 if bins > 64 else 0.1,
                      xaxis_title="value", yaxis_title="count", showlegend=False)
    return fig


def reduction_accuracy(run_df: pd.DataFrame, title: str = "Numerical accuracy vs tolerance") -> go.Figure:
    df = _ok(run_df)[["mode_title", "abs_error"]].copy()
    if df.empty:
        return _empty(title, "No results.")
    fig = go.Figure(go.Bar(x=df["mode_title"], y=df["abs_error"], marker_color="#22D3EE",
                           text=["exact (0)" if v == 0 else f"{v:.2e}" for v in df["abs_error"]],
                           textposition="outside"))
    fig.update_layout(template=TEMPLATE, title=title + " (|sum − compensated reference|)", height=320,
                      yaxis_title="absolute error", showlegend=False)
    if (df["abs_error"] > 0).any():
        fig.update_yaxes(type="log")
    return fig


def mc_accuracy(points: pd.DataFrame, title: str = "π estimate vs sample count") -> go.Figure:
    """points: columns samples, pi_estimate, std_error (one row per run)."""
    data = points.dropna(subset=["samples", "pi_estimate", "std_error"]).sort_values("samples")
    if data.empty:
        return _empty(title, "No estimates.")
    fig = go.Figure()
    fig.add_scatter(x=data["samples"], y=data["pi_estimate"], mode="markers+lines", name="estimate",
                    line=dict(color="#4C8DFF", width=2),
                    error_y=dict(type="data", array=data["std_error"], color=VIOLET, thickness=1.5),
                    hovertemplate="N=%{x:,}<br>π≈%{y:.8f}<extra></extra>")
    fig.add_hline(y=math.pi, line=dict(color="#22D3EE", dash="dash", width=1.5),
                  annotation_text="π", annotation_font_color="#22D3EE")
    fig.update_layout(template=TEMPLATE, title=title + " (error bars: ±1 theoretical SE)", height=380,
                      xaxis_title="samples N", yaxis_title="π estimate")
    if data["samples"].nunique() > 1:
        fig.update_xaxes(type="log")
    return fig


def mc_error(points: pd.DataFrame, title: str = "Absolute error vs theoretical standard error") -> go.Figure:
    data = points.dropna(subset=["samples", "abs_error", "std_error"]).sort_values("samples")
    if data.empty:
        return _empty(title, "No estimates.")
    fig = go.Figure()
    fig.add_scatter(x=data["samples"], y=data["abs_error"], mode="markers+lines", name="|π_est − π|",
                    line=dict(color="#4C8DFF", width=2))
    fig.add_scatter(x=data["samples"], y=data["std_error"], mode="lines", name="SE = 4·√(p(1−p)/N)",
                    line=dict(color=VIOLET, dash="dash"))
    fig.update_layout(template=TEMPLATE, title=title, height=360, xaxis_title="samples N",
                      yaxis_title="error")
    if data["samples"].nunique() > 1:
        fig.update_xaxes(type="log")
    if (data["abs_error"] > 0).all():
        fig.update_yaxes(type="log")
    return fig


# ------------------------------------------------- generic configuration bars
def metric_bars(df: pd.DataFrame, x: str, y: str, title: str, y_title: str, color: Optional[str] = None,
                colors: Optional[list] = None, log_y: bool = False, text_fmt: str = ".3g",
                height: int = 340, note: str = "No data for this chart.") -> go.Figure:
    """One bar per row (x already unique); NaN values are left out, never drawn as 0."""
    data = df[[x, y] + ([color] if color else [])].dropna(subset=[y]) if not df.empty else df
    if data is None or data.empty:
        return _empty(title, note)
    fig = go.Figure()
    if color:
        for i, (key, part) in enumerate(data.groupby(color, sort=False)):
            fig.add_bar(x=part[x].astype(str), y=part[y], name=str(key), marker_color=SERIES[i % len(SERIES)],
                        text=[format(v, text_fmt) for v in part[y]], textposition="outside",
                        cliponaxis=False)
        fig.update_layout(barmode="group")
    else:
        fig.add_bar(x=data[x].astype(str), y=data[y], marker_color=colors or BLUE,
                    text=[format(v, text_fmt) for v in data[y]], textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False)
    fig.update_layout(template=TEMPLATE, title=title, height=height, yaxis_title=y_title)
    if log_y:
        fig.update_yaxes(type="log")
    return fig


def overhead_bars(df: pd.DataFrame, x: str = "mode_title", title: str = "Transfer overhead") -> go.Figure:
    """(end-to-end - compute) / end-to-end for CUDA results, in %."""
    data = _ok(df)
    data = data[data["is_cuda"].astype(bool)] if "is_cuda" in data else data
    data = data.dropna(subset=["transfer_overhead"]) if "transfer_overhead" in data else data.iloc[0:0]
    if data.empty:
        return _empty(title, "No CUDA results with both kernel and end-to-end times.")
    d = data.assign(pct=data["transfer_overhead"] * 100)
    fig = metric_bars(d, x, "pct", title + " (% of end-to-end time outside the kernels)", "%",
                      colors=[CYAN] * len(d), text_fmt=".1f")
    fig.update_yaxes(range=[0, 105])
    return fig


def memory_bars(df: pd.DataFrame, x: str = "mode_title", title: str = "Memory (engine estimate)") -> go.Figure:
    """Host and device bytes reported by the engine (MB)."""
    cols = [c for c in ("host_bytes", "device_bytes") if c in df]
    data = _ok(df)
    if data.empty or not cols or data[cols].isna().all().all():
        return _empty(title, "The engine reports memory for population fitness evaluation only.")
    fig = go.Figure()
    for col, name, colr in (("host_bytes", "host", BLUE), ("device_bytes", "device", CYAN)):
        if col in data and data[col].notna().any():
            part = data.dropna(subset=[col])
            fig.add_bar(x=part[x].astype(str), y=part[col] / 1e6, name=name, marker_color=colr,
                        text=[f"{v / 1e6:.1f}" for v in part[col]], textposition="outside", cliponaxis=False)
    fig.update_layout(template=TEMPLATE, title=title, height=340, barmode="group", yaxis_title="MB")
    return fig


def compute_vs_e2e(df: pd.DataFrame, x: str = "mode_title",
                   title: str = "CUDA compute (kernel) vs end-to-end") -> go.Figure:
    data = _ok(df)
    data = data[data["is_cuda"].astype(bool)].dropna(subset=["compute_median_ms", "end_to_end_ms"])
    if data.empty:
        return _empty(title, "No CUDA results.")
    fig = go.Figure()
    fig.add_bar(name="kernel / compute", x=data[x].astype(str), y=data["compute_median_ms"], marker_color=CYAN)
    fig.add_bar(name="end-to-end", x=data[x].astype(str), y=data["end_to_end_ms"], marker_color=VIOLET)
    fig.update_layout(template=TEMPLATE, title=title, height=360, barmode="group", yaxis_title="ms (median)")
    return fig


# ------------------------------------------- Workload 6 driver (E3/E4) charts
def ablation_chart(d: pd.DataFrame, title: str = "E3a — cumulative ablation S0 → S6") -> go.Figure:
    """Compute median (IQR whiskers) and end-to-end per stage, in stage order."""
    if d.empty:
        return _empty(title, "Run experiment group E3a (python -m engine.popeval_experiments --group E3a).")
    d = d.copy()
    d["order"] = d["label"].str.slice(1, 2).astype(int)
    d = d.sort_values("order")
    lo = (d["compute_median_ms"] - d["compute_q1_ms"]).clip(lower=0)
    hi = (d["compute_q3_ms"] - d["compute_median_ms"]).clip(lower=0)
    fig = go.Figure()
    fig.add_bar(x=d["label"], y=d["compute_median_ms"], name="compute (kernel)", marker_color=CYAN,
                error_y=dict(type="data", symmetric=False, array=hi, arrayminus=lo, color=MUTED, thickness=1))
    fig.add_scatter(x=d["label"], y=d["end_to_end_median_ms"], name="end-to-end", mode="lines+markers",
                    line=dict(color=VIOLET, width=2))
    fig.update_layout(template=TEMPLATE, title=title, height=380, yaxis_title="ms (median)")
    return fig


def tile_block_chart(d: pd.DataFrame, title: str = "E3c — candidate tile × block size") -> go.Figure:
    if d.empty:
        return _empty(title, "Run experiment group E3c.")
    fig = go.Figure()
    for i, (block, part) in enumerate(d.sort_values("cand_tile").groupby("block_size")):
        fig.add_bar(x=[f"T = {int(t)}" for t in part["cand_tile"]], y=part["compute_median_ms"],
                    name=f"block {int(block)}", marker_color=SERIES[i % len(SERIES)],
                    customdata=part["regs_per_thread"],
                    hovertemplate="%{x}<br>%{y:.3f} ms<br>%{customdata} regs/thread<extra></extra>",
                    text=[f"{v:.1f}" for v in part["compute_median_ms"]], textposition="outside",
                    cliponaxis=False)
    fig.update_layout(template=TEMPLATE, title=title, height=360, barmode="group",
                      yaxis_title="compute ms (median)")
    return fig


def registers_chart(d: pd.DataFrame, title: str = "Registers per thread and local memory") -> go.Figure:
    data = d.dropna(subset=["regs_per_thread"]) if not d.empty else d
    if data.empty:
        return _empty(title, "No CUDA records with register counts.")
    data = data.drop_duplicates("label")
    spills = data["local_bytes"].fillna(0)
    fig = go.Figure(go.Bar(x=data["label"], y=data["regs_per_thread"],
                           marker_color=[BAD if s > 0 else BLUE for s in spills],
                           text=[f"{int(r)}" + (f" · {int(s)} B local" if s > 0 else "")
                                 for r, s in zip(data["regs_per_thread"], spills)],
                           textposition="outside", cliponaxis=False))
    fig.update_layout(template=TEMPLATE, title=title + " (red = spills to local memory)", height=360,
                      yaxis_title="registers / thread", showlegend=False)
    return fig
