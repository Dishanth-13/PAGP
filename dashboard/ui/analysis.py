"""Data-driven observations (pure Python + pandas, no Streamlit).

Every observation is computed from the flat results table of the current
session. Each rule only fires when the data needed for it exists, and the
text quotes the measured numbers. Explanations ("why") are phrased as the
mechanism that the measurement is consistent with, not as universal truths.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass
class Observation:
    workload: str
    topic: str
    text: str
    kind: str = "info"   # info | good | warning
    evidence: str = ""   # the configurations / records the text is computed from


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


def popeval_session(df: pd.DataFrame) -> list[Observation]:
    """Workload 6 comparisons inside the session (same N, P and table kind only)."""
    out = []
    data = _ok(df)
    pe = data[data["workload"] == "popeval"]
    if pe.empty:
        return out
    for (n, pop, tk), part in pe.groupby(["n", "population", "table_kind"]):
        cell = f"N={n:,.0f}, P={pop:,.0f}, {tk} tables"
        # basic vs optimized CUDA
        b = part[part["mode"] == "cuda_basic"]
        o = part[part["mode"] == "cuda_optimized"]
        if not b.empty and not o.empty:
            kb, ko = b["compute_median_ms"].min(), o["compute_median_ms"].min()
            eb, eo = b["end_to_end_ms"].min(), o["end_to_end_ms"].min()
            best = o.loc[o["compute_median_ms"].idxmin()]
            out.append(Observation(
                "popeval", "CUDA optimization benefit",
                f"{cell}: the optimized kernel ({best['variant']}) needs {ko:.3g} ms vs {kb:.3g} ms for the S0 "
                f"baseline ({kb / ko:.2f}× kernel); end-to-end {eb:.3g} → {eo:.3g} ms ({eb / eo:.2f}×).",
                "good" if kb / ko > 1 else "warning",
                evidence=f"fastest of {len(b)} basic and {len(o)} optimized result(s) for {cell}"))
        # OpenMP strategies
        omp = part[part["mode"] == "openmp"].dropna(subset=["omp_strategy"])
        if omp["omp_strategy"].nunique() >= 2:
            by = omp.groupby("omp_strategy")["compute_median_ms"].median()
            names = {1: "population-parallel", 2: "item-parallel"}
            fast, slow = by.idxmin(), by.idxmax()
            out.append(Observation(
                "popeval", "OpenMP strategy",
                f"{cell}: {names.get(int(fast))} took {by[fast]:.3g} ms vs {by[slow]:.3g} ms for "
                f"{names.get(int(slow))} ({by[slow] / by[fast]:.2f}×). With P={pop:,.0f} candidates "
                + ("there are enough independent candidates to keep every thread busy."
                   if int(fast) == 1 else "splitting the items gives more parallel work than the candidates do."),
                "info", evidence=f"median over {len(omp)} OpenMP result(s), thread counts "
                                 f"{sorted(int(t) for t in omp['threads'].dropna().unique())}"))
        # resident vs re-uploaded tables
        tab = o.dropna(subset=["tables"])
        if tab["tables"].nunique() >= 2:
            by = tab.groupby("tables")[["end_to_end_ms", "h2d_ms"]].median()
            if 1 in by.index and 2 in by.index:
                out.append(Observation(
                    "popeval", "Resident tables",
                    f"{cell}: resident tables cut the median end-to-end time from {by.loc[2, 'end_to_end_ms']:.3g} ms "
                    f"to {by.loc[1, 'end_to_end_ms']:.3g} ms (H2D {by.loc[2, 'h2d_ms']:.3g} → "
                    f"{by.loc[1, 'h2d_ms']:.3g} ms): the 68·N-byte tables are uploaded once instead of every run.",
                    "good" if by.loc[1, "end_to_end_ms"] < by.loc[2, "end_to_end_ms"] else "info",
                    evidence="Optimized CUDA results with tables = resident and re-uploaded"))
    return out


def driver_observations(dd: pd.DataFrame) -> list[Observation]:
    """Observations from completed experiment-driver records (E3a/E3b/E3c/E4)."""
    out = []
    if dd is None or dd.empty:
        return out
    ok = dd[dd["status"] == "completed"]
    a = ok[ok["group"] == "E3a"].dropna(subset=["stage"])
    if a["stage"].nunique() >= 2:
        a = a.assign(order=a["stage"].str[1].astype(int)).sort_values("order")
        t = a.set_index("stage")["compute_median_ms"]
        steps = [(prev, cur, t[prev] / t[cur]) for prev, cur in zip(t.index[:-1], t.index[1:])]
        best = max(steps, key=lambda x: x[2])
        worst = min(steps, key=lambda x: x[2])
        text = (f"Ablation at N={a['n_items'].iloc[0]:,.0f}, P={a['population'].iloc[0]:,.0f}: kernel time "
                f"{t.iloc[0]:.3g} ms ({t.index[0]}) → {t.iloc[-1]:.3g} ms ({t.index[-1]}), "
                f"{t.iloc[0] / t.iloc[-1]:.2f}× overall. Largest single step: {best[0]}→{best[1]} "
                f"({best[2]:.2f}×).")
        if worst[2] < 1:
            text += f" {worst[0]}→{worst[1]} made the kernel slower ({worst[2]:.2f}×)."
        out.append(Observation("popeval", "CUDA optimization ablation", text, "good",
                               evidence="E3a records: " + ", ".join(f"{k} {v:.3g} ms" for k, v in t.items())))
    b = ok[ok["group"] == "E3b"]
    if len(b) >= 2 and not a.empty and "S5" in set(a["stage"]):
        s5 = a[a["stage"] == "S5"]["compute_median_ms"].iloc[0]
        b = b.assign(cost=b["compute_median_ms"] / s5).sort_values("cost", ascending=False)
        top = b.iloc[0]
        out.append(Observation("popeval", "Most important optimization",
                               f"Removing one switch from S5 ({s5:.3g} ms): the largest slowdown comes from "
                               f"'{top['label']}' ({top['compute_median_ms']:.3g} ms, {top['cost']:.2f}×).",
                               "info", evidence="E3b: " + ", ".join(f"{r.label} {r.compute_median_ms:.3g} ms"
                                                                    for r in b.itertuples())))
    c = ok[ok["group"] == "E3c"]
    if len(c) >= 2:
        best = c.loc[c["compute_median_ms"].idxmin()]
        worst = c.loc[c["compute_median_ms"].idxmax()]
        out.append(Observation("popeval", "Candidate tiling",
                               f"Fastest tile/block: T={best['cand_tile']:.0f}, block {best['block_size']:.0f} "
                               f"({best['compute_median_ms']:.3g} ms, {best['regs_per_thread']:.0f} regs/thread) vs "
                               f"slowest T={worst['cand_tile']:.0f}, block {worst['block_size']:.0f} "
                               f"({worst['compute_median_ms']:.3g} ms): reusing each item's table data for several "
                               f"candidates trades registers for fewer table loads.", "info",
                               evidence=f"{len(c)} E3c records"))
    e4 = ok[ok["group"] == "E4"]
    if len(e4) >= 2:
        best = e4.loc[e4["compute_median_ms"].idxmin()]
        worst = e4.loc[e4["compute_median_ms"].idxmax()]
        out.append(Observation("popeval", "Block size",
                               f"Mode 3 defaults: block {best['block_size']:.0f} is fastest "
                               f"({best['compute_median_ms']:.3g} ms), block {worst['block_size']:.0f} slowest "
                               f"({worst['compute_median_ms']:.3g} ms, {worst['compute_median_ms'] / best['compute_median_ms']:.2f}×).",
                               "warning" if best["block_size"] != 256 else "info",
                               evidence=", ".join(f"block {r.block_size:.0f}: {r.compute_median_ms:.3g} ms"
                                                  for r in e4.sort_values("block_size").itertuples())))
    cuda = ok.dropna(subset=["regs_per_thread"])
    if not cuda.empty:
        spills = cuda[cuda["local_bytes"].fillna(0) > 0]
        out.append(Observation("popeval", "Registers and spills",
                               f"{cuda['regs_per_thread'].min():.0f}–{cuda['regs_per_thread'].max():.0f} registers "
                               f"per thread across {len(cuda)} CUDA record(s); "
                               + (f"{len(spills)} spill to local memory." if len(spills) else "none spills to local memory."),
                               "warning" if len(spills) else "good", evidence="cudaFuncGetAttributes per record"))
    share = ok.dropna(subset=["transfer_share"])
    if not share.empty:
        out.append(Observation("popeval", "GPU transfer overhead",
                               f"In the driver records {share['transfer_share'].median():.0%} of the end-to-end time "
                               f"is spent outside the kernels (median; range {share['transfer_share'].min():.0%}–"
                               f"{share['transfer_share'].max():.0%}); per run the median H2D copy takes "
                               f"{share['h2d_median_ms'].median():.3g} ms and D2H "
                               f"{share['d2h_median_ms'].median():.3g} ms.", "warning"
                               if share["transfer_share"].median() > 0.3 else "info",
                               evidence=f"{len(share)} completed CUDA records"))
    return out


def missing_experiments(df: pd.DataFrame, workload: str, dd: Optional[pd.DataFrame] = None) -> list[str]:
    """What to run for the analyses that have no data yet."""
    need = []
    data = _ok(df[df["workload"] == workload]) if not df.empty else df
    if data.empty:
        return [f"Run at least one {workload} experiment with Sequential CPU included."]
    if data["size"].nunique() < 2:
        need.append("Several problem sizes in one experiment (scaling, crossover).")
    if data[data["mode"] == "openmp"]["threads"].nunique() < 2:
        need.append("OpenMP with two or more thread counts (thread scalability, efficiency).")
    if not (data["mode"] == "sequential").any():
        need.append("Sequential CPU in the same run (speedups and efficiency).")
    if not data["is_cuda"].astype(bool).any():
        need.append("A CUDA mode (kernel vs end-to-end, transfer overhead), if a GPU is available.")
    if workload == "popeval":
        if dd is None or dd.empty or not (dd["group"] == "E3a").any():
            need.append("Driver group E3a for the S0–S6 ablation: python -m engine.popeval_experiments --group E3a")
        if dd is None or dd.empty or not (dd["group"] == "E3b").any():
            need.append("Driver group E3b for the leave-one-out analysis (--group E3b).")
        if dd is None or dd.empty or not (dd["group"] == "E2").any():
            need.append("Driver group E2 for OpenMP strategy × schedule × threads (--group E2).")
    return need


def all_observations(df: pd.DataFrame) -> list[Observation]:
    if df.empty:
        return []
    return (crossover(df) + transfer_overhead(df) + thread_scaling(df) + workload_specific(df)
            + popeval_session(df))
