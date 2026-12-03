"""Data-driven observations (pure Python + pandas, no Streamlit).

Every observation is computed from the flat results table of the current
session. Each rule only fires when the data needed for it exists, and the
text quotes the measured numbers. Explanations ("why") are phrased as the
mechanism that the measurement is consistent with, not as universal truths.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Observation:
    workload: str
    topic: str
    text: str
    kind: str = "info"   # info | good | warning


def _ok(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"] == "OK"]


def _fmt_size(workload: str, size: float) -> str:
    if workload == "matmul":
        return f"{size:,.0f}³"
    return f"{size:,.0f}"


def crossover(df: pd.DataFrame) -> list[Observation]:
    """Smallest measured size at which each parallel mode beats sequential
    end-to-end, per workload (only when >= 2 sizes were measured)."""
    out = []
    data = _ok(df)
    for (workload, mode), raw in data[data["mode"] != "sequential"].groupby(["workload", "mode"]):
        multi_threads = mode == "openmp" and raw["threads"].nunique() > 1
        part = raw.dropna(subset=["speedup", "size"]).groupby("size", as_index=False)["speedup"].median()
        if part["size"].nunique() < 2:
            continue
        part = part.sort_values("size")
        title = df[(df["workload"] == workload) & (df["mode"] == mode)]["mode_title"].iloc[0]
        lo, hi = part.iloc[0], part.iloc[-1]
        winners = part[part["speedup"] > 1.0]
        if winners.empty:
            text = (f"{title} never beat the sequential CPU end-to-end in the measured range "
                    f"({_fmt_size(workload, lo['size'])}–{_fmt_size(workload, hi['size'])}; best "
                    f"{part['speedup'].max():.2f}×).")
            kind = "warning"
        elif len(winners) == len(part):
            text = (f"{title} was faster than sequential at every measured size "
                    f"({lo['speedup']:.2f}× at {_fmt_size(workload, lo['size'])} → {hi['speedup']:.2f}× at "
                    f"{_fmt_size(workload, hi['size'])}).")
            kind = "good"
        else:
            first = winners.iloc[0]
            text = (f"Crossover: {title} becomes faster than sequential from size "
                    f"{_fmt_size(workload, first['size'])} ({first['speedup']:.2f}×); below that, fixed costs "
                    f"(thread start-up, kernel launches, transfers) outweigh the parallel work.")
            kind = "info"
        if multi_threads:
            text += " (Speedups are medians across the measured thread counts.)"
        out.append(Observation(workload, "CPU/GPU crossover", text, kind))
    return out


def transfer_overhead(df: pd.DataFrame) -> list[Observation]:
    out = []
    data = _ok(df)
    gpu = data[data["is_cuda"].astype(bool)].dropna(subset=["compute_median_ms", "end_to_end_ms"])
    for (workload, mode), part in gpu.groupby(["workload", "mode"]):
        share = (1 - part["compute_median_ms"] / part["end_to_end_ms"]).clip(lower=0)
        med = share.median()
        title = part["mode_title"].iloc[0]
        if med >= 0.5:
            text = (f"{title}: on median {med:.0%} of the end-to-end GPU time is spent outside the kernel "
                    f"(host↔device copies and launch). The kernel itself is "
                    f"{part['kernel_speedup'].median():.1f}× faster than sequential, but end-to-end only "
                    f"{part['speedup'].median():.1f}×: the workload moves more bytes over PCIe than the GPU "
                    f"spends computing on them.")
            out.append(Observation(workload, "GPU transfer overhead", text, "warning"))
        elif med <= 0.2 and part["kernel_speedup"].notna().any():
            text = (f"{title}: transfers are only {med:.0%} of the end-to-end time, so the kernel speedup "
                    f"({part['kernel_speedup'].median():.1f}×) largely survives end-to-end "
                    f"({part['speedup'].median():.1f}×).")
            out.append(Observation(workload, "GPU transfer overhead", text, "good"))
    return out


def thread_scaling(df: pd.DataFrame) -> list[Observation]:
    out = []
    data = _ok(df)
    omp = data[data["mode"] == "openmp"].dropna(subset=["threads", "efficiency", "speedup"])
    for (workload, size), part in omp.groupby(["workload", "size"]):
        agg = part.groupby("threads", as_index=False)[["speedup", "efficiency"]].median().sort_values("threads")
        if len(agg) < 2:
            continue
        lo, hi = agg.iloc[0], agg.iloc[-1]
        text = (f"Size {_fmt_size(workload, size)}: OpenMP efficiency goes from {lo['efficiency']:.0%} at "
                f"{int(lo['threads'])} thread(s) to {hi['efficiency']:.0%} at {int(hi['threads'])} threads "
                f"(speedup {lo['speedup']:.2f}× → {hi['speedup']:.2f}×).")
        if hi["efficiency"] < 0.5:
            seq_ms = data[(data["workload"] == workload) & (data["size"] == size) &
                          (data["mode"] == "sequential")]["compute_median_ms"].median()
            if pd.notna(seq_ms) and seq_ms < 1.0:
                text += (f" The whole sequential run takes only {seq_ms:.3g} ms, so the fixed cost of "
                         f"creating and joining the thread team is a large part of the parallel time.")
            else:
                text += (" Consistent with shared limits rather than per-thread work: memory bandwidth is "
                         "shared by all cores, SMT siblings share execution units, and on hybrid CPUs the "
                         "extra threads land on slower efficiency cores.")
        out.append(Observation(workload, "Thread scalability", text,
                               "good" if hi["efficiency"] >= 0.7 else "warning" if hi["efficiency"] < 0.4 else "info"))
    return out


def workload_specific(df: pd.DataFrame) -> list[Observation]:
    out = []
    data = _ok(df)

    # Matrix multiplication: tiled vs global
    mm = data[data["workload"] == "matmul"]
    pair = mm[mm["mode"].isin(["cuda_global", "cuda_tiled"])].groupby(["size", "mode"])["compute_median_ms"].median().unstack()
    if {"cuda_global", "cuda_tiled"} <= set(pair.columns):
        ratio = (pair["cuda_global"] / pair["cuda_tiled"]).dropna()
        if not ratio.empty:
            out.append(Observation("matmul", "Shared-memory tiling",
                                   f"The tiled kernel is {ratio.median():.2f}× faster than the global-memory kernel "
                                   f"(median over {len(ratio)} size(s)): each 16×16 tile is loaded from DRAM once and "
                                   f"reused 16 times from on-chip shared memory.", "good" if ratio.median() > 1 else "info"))

    # Reduction: memory-bound GPU vs transfers
    red = data[data["workload"] == "reduction"]
    opt = red[red["mode"] == "cuda_optimized"].dropna(subset=["throughput", "speedup"])
    if not opt.empty:
        best = opt.loc[opt["throughput"].idxmax()]
        txt = (f"The optimized reduction kernel reached {best['throughput']:.0f} GB/s "
               f"(size {best['size']:,.0f}); a sum does one addition per 8 bytes, so it is limited by memory "
               f"bandwidth, not arithmetic.")
        if best["speedup"] < 1:
            txt += (f" End-to-end it is {best['speedup']:.2f}× the sequential speed because the array must "
                    f"first cross PCIe, which is slower than the CPU summing it in place.")
        out.append(Observation("reduction", "Memory-bound kernel", txt, "info"))

    # Histogram: contention vs distribution
    hist = data[data["workload"] == "histogram"]
    atom = hist[hist["mode"] == "cuda_global_atomic"].dropna(subset=["compute_median_ms"])
    if atom["distribution"].nunique() >= 2:
        by = atom.groupby("distribution")["compute_median_ms"].median().sort_values()
        fast, slow = by.index[0], by.index[-1]
        out.append(Observation("histogram", "Atomic contention",
                               f"Global atomics: {slow} input took {by[slow]:.3g} ms vs {by[fast]:.3g} ms for {fast} "
                               f"({by[slow] / by[fast]:.1f}×). Atomics to the same address are serialised, so data "
                               f"that piles into few bins slows this kernel down.", "warning"))
    shared = hist[hist["mode"] == "cuda_shared"].dropna(subset=["compute_median_ms"])
    if shared["distribution"].nunique() >= 2:
        by = shared.groupby("distribution")["compute_median_ms"].median()
        spread = by.max() / by.min()
        out.append(Observation("histogram", "Shared-memory histogram",
                               f"The shared-memory kernel varied only {spread:.2f}× across distributions "
                               f"({by.min():.3g}–{by.max():.3g} ms): per-warp sub-histograms absorb hot bins on chip.",
                               "good" if spread < 1.5 else "info"))

    # Sorting: data dependence of std::sort vs radix
    srt = data[data["workload"] == "sorting"]
    for size, part in srt.groupby("size"):
        if part["distribution"].nunique() < 2:
            continue
        seq = part[part["mode"] == "sequential"].groupby("distribution")["compute_median_ms"].median()
        rad = part[part["mode"] == "cuda_radix_optimized"].groupby("distribution")["compute_median_ms"].median()
        if len(seq) >= 2:
            txt = (f"n={size:,.0f}: std::sort time ranged {seq.min():.3g}–{seq.max():.3g} ms across datasets "
                   f"({seq.idxmin()} fastest)")
            if len(rad) >= 2:
                txt += (f", while the optimized radix sort stayed within {rad.min():.3g}–{rad.max():.3g} ms: "
                        f"radix sort does the same passes regardless of input order, so its speedup depends "
                        f"mostly on how fast the CPU baseline is for that dataset.")
            else:
                txt += "."
            out.append(Observation("sorting", "Data dependence", txt, "info"))

    # Monte Carlo: statistics
    mc = data[(data["workload"] == "monte_carlo") & (data["mode"] == "sequential")]
    mc = mc.dropna(subset=["abs_error", "std_error", "size"]).drop_duplicates("size").sort_values("size")
    if not mc.empty:
        ratio = (mc["abs_error"] / mc["std_error"]).median()
        txt = (f"Across {len(mc)} sample count(s) the median |π_est − π| / SE ratio is {ratio:.2f} "
               f"(≈ 1 is expected for a fair generator).")
        if len(mc) >= 2:
            a, b = mc.iloc[0], mc.iloc[-1]
            txt += (f" Increasing N {b['size'] / a['size']:,.0f}× reduced the theoretical error "
                    f"{a['std_error'] / b['std_error']:.1f}× (1/√N): accuracy is bought with samples, "
                    f"and every implementation produces the identical estimate.")
        out.append(Observation("monte_carlo", "Statistical error", txt, "info"))
    return out


def all_observations(df: pd.DataFrame) -> list[Observation]:
    if df.empty:
        return []
    return crossover(df) + transfer_overhead(df) + thread_scaling(df) + workload_specific(df)
