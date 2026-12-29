"""Generates every data figure and the numeric tables of the paper from the raw records.

Inputs (all inside paper/data):
  w1to5.json            written by run_benchmarks.py (workloads 1-5)
  popeval_full/         copy of the experiment-driver run (results.jsonl, manifest.json)
Outputs:
  figures/*.pdf         vector figures
  data/tables.txt       every number used in the tables and text, with its source
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
DATA = PAPER / "data"
FIG = PAPER / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "legend.fontsize": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.linewidth": 1.0, "lines.markersize": 3.2, "pdf.fonttype": 42, "axes.grid": True,
    "grid.linewidth": 0.3, "grid.color": "#d0d0d0", "legend.frameon": False,
})
C_OMP, C_BAS, C_OPT, C_KER = "#1b7837", "#e08214", "#2166ac", "#2166ac"
LOG: list[str] = []


def note(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print(s)


# ---------------------------------------------------------------- loading
def load_w15():
    d = json.loads((DATA / "w1to5.json").read_text(encoding="utf-8"))
    return d["environment"], d["records"]


def rows_by_mode(rec):
    return {r["mode"]: r for r in rec["rows"]}


def load_w6():
    path = DATA / "popeval_full" / "results.jsonl"
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return recs


def med(r, k):
    t = (r.get("timing") or {}).get(k) or {}
    return t.get("median_ms")


# ------------------------------------------------------------- W1-W5 data
def w15_series(recs):
    """workload -> list of (size, rows_by_mode, params)."""
    out = defaultdict(list)
    for rec in recs:
        p = rec["params"]
        w = rec["workload"]
        if w == "histogram" and p.get("distribution") != "uniform":
            continue
        if w == "sorting" and p.get("distribution") != "uniform":
            continue
        size = p.get("n") or p.get("samples")
        out[w].append((size, rows_by_mode(rec), p))
    for w in out:
        out[w].sort(key=lambda t: t[0])
    return out


BASIC = {"matmul": "cuda_global", "reduction": "cuda_basic", "histogram": "cuda_global_atomic",
         "sorting": "cuda_radix_basic", "monte_carlo": None}
OPT = {"matmul": "cuda_tiled", "reduction": "cuda_optimized", "histogram": "cuda_shared",
       "sorting": "cuda_radix_optimized", "monte_carlo": "cuda"}
TITLE = {"matmul": "W1 matrix mult. ($n^3$)", "reduction": "W2 reduction", "histogram": "W3 histogram (uniform)",
         "sorting": "W4 sorting (uniform)", "monte_carlo": "W5 Monte Carlo"}
XLAB = {"matmul": "matrix order $n$", "reduction": "elements $n$", "histogram": "elements $n$",
        "sorting": "keys $n$", "monte_carlo": "samples $N$"}


def check_modes(series):
    for w, lst in series.items():
        for size, rows, _ in lst:
            for m, r in rows.items():
                if r["status"] != "OK" or r["valid"] is not True:
                    note(f"WARNING {w} n={size} {m}: status={r['status']} valid={r['valid']}")


def fig_scaling(series):
    order = ["matmul", "reduction", "histogram", "sorting", "monte_carlo"]
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.72))
    for ax, w in zip(axes, order):
        lst = series[w]
        xs = [s for s, _, _ in lst]
        def col(mode, key):
            return [rows[mode][key] if mode in rows and rows[mode][key] else np.nan for _, rows, _ in lst]
        ax.plot(xs, col("openmp", "speedup"), "o-", color=C_OMP, label="OpenMP (16 thr)")
        if BASIC[w]:
            ax.plot(xs, col(BASIC[w], "speedup"), "s-", color=C_BAS, label="CUDA basic, end-to-end")
        ax.plot(xs, col(OPT[w], "speedup"), "D-", color=C_OPT, label="CUDA optimized, end-to-end")
        ax.plot(xs, col(OPT[w], "kernel_speedup"), "D--", color=C_KER, mfc="white",
                label="CUDA optimized, kernel only")
        ax.axhline(1.0, color="black", lw=0.6)
        ax.set_xscale("log", base=2 if w == "matmul" else 10)
        ax.set_yscale("log")
        if w == "matmul":
            ax.set_xticks(xs)
            ax.set_xticklabels([str(x) for x in xs])
        ax.set_title(TITLE[w], pad=2)
        ax.set_xlabel(XLAB[w], labelpad=1)
        ax.tick_params(pad=1.5)
    axes[0].set_ylabel("speedup vs. sequential")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(FIG / "scaling.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_breakdown(series, w6):
    """Share of H2D / kernel / D2H in the optimized CUDA end-to-end time at the largest size."""
    items = []
    for w in ["matmul", "reduction", "histogram", "sorting", "monte_carlo"]:
        size, rows, _ = series[w][-1]
        r = rows[OPT[w]]
        items.append((f"{TITLE[w].split(' (')[0]}", r["h2d_ms"] or 0.0, r["compute_median_ms"],
                      r["d2h_ms"] or 0.0, r["end_to_end_ms"], size))
    e1 = [r for r in w6 if r["group"] == "E1" and r["mode_label"] == "cuda_optimized"
          and r["n_items"] == 1_000_000 and r["population"] == 64]
    if e1:
        r = e1[0]
        items.append(("W6 population fitness", med(r, "h2d"), med(r, "compute"), med(r, "d2h"),
                      med(r, "end_to_end"), "N=1e6,P=64"))
    fig, ax = plt.subplots(figsize=(3.45, 1.5))
    names = [i[0] for i in items][::-1]
    h2d = np.array([i[1] for i in items][::-1]); ker = np.array([i[2] for i in items][::-1])
    d2h = np.array([i[3] for i in items][::-1]); e2e = np.array([i[4] for i in items][::-1])
    tot = h2d + ker + d2h
    y = np.arange(len(items))
    ax.barh(y, 100 * h2d / tot, color="#f4a582", label="H2D copy", height=0.62)
    ax.barh(y, 100 * ker / tot, left=100 * h2d / tot, color=C_OPT, label="kernel", height=0.62)
    ax.barh(y, 100 * d2h / tot, left=100 * (h2d + ker) / tot, color="#92c5de", label="D2H copy", height=0.62)
    for yi, e in zip(y, e2e):
        ax.text(101.5, yi, f"{e:.3g} ms", va="center", fontsize=5.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of H2D + kernel + D2H time (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "breakdown.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    for i in items:
        note(f"breakdown {i[0]} size={i[5]} h2d={i[1]:.4g} kernel={i[2]:.4g} d2h={i[3]:.4g} e2e={i[4]:.4g} "
             f"h2d+d2h share={(i[1] + i[3]) / (i[1] + i[2] + i[3]) * 100:.1f}%")


def fig_ablation(w6):
    e3a = [r for r in w6 if r["group"] == "E3a" and r["status"] == "completed"]
    order = {"S0": 0, "S1": 1, "S2": 2, "S3": 3, "S4": 4}
    def key(r):
        lab = r["label"]
        return order.get(lab.split()[0], 5 if lab.startswith("S5") else 6)
    e3a.sort(key=key)
    labels = [r["label"].replace(" (", "\n(") for r in e3a]
    ker = [med(r, "compute") for r in e3a]
    e2e = [med(r, "end_to_end") for r in e3a]
    x = np.arange(len(e3a))
    fig, ax = plt.subplots(figsize=(3.45, 1.45))
    ax.bar(x - 0.2, e2e, 0.4, color="#9ecae1", label="end-to-end (H2D+kernel+D2H)")
    ax.bar(x + 0.2, ker, 0.4, color=C_OPT, label="kernel")
    for xi, k in zip(x, ker):
        ax.text(xi + 0.2, k + 1, f"{k:.1f}", ha="center", fontsize=5.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=5.9)
    ax.set_ylabel("median time (ms)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "ablation.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    for r in e3a:
        note(f"E3a {r['label']}: kernel={med(r, 'compute'):.3f} h2d={med(r, 'h2d'):.3f} d2h={med(r, 'd2h'):.3f} "
             f"e2e={med(r, 'end_to_end'):.3f} upload={r['timing'].get('table_upload_ms')} "
             f"regs={r['resources']['regs_per_thread']} Mitem/s={r['throughput_mitems']:.0f} "
             f"err/bound={r['validation']['max_error_ratio']:.2e} spec={r['spec']}")


def fig_tiles(w6):
    e3c = [r for r in w6 if r["group"] == "E3c"]
    e4 = sorted([r for r in w6 if r["group"] == "E4"], key=lambda r: r["block_size"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.45, 1.4), gridspec_kw={"width_ratios": [1.15, 1]})
    for blk, mk, c in ((128, "o-", "#1b7837"), (256, "s-", "#762a83")):
        pts = sorted([(r["spec"]["cand_tile"], med(r, "compute"), r) for r in e3c
                      if r["block_size"] == blk and r["status"] == "completed"])
        a1.plot([p[0] for p in pts], [p[1] for p in pts], mk, color=c, label=f"block {blk}")
        for t, v, r in pts:
            note(f"E3c T={t} block={blk}: kernel={v:.3f} e2e={med(r, 'end_to_end'):.3f} "
                 f"regs={r['resources']['regs_per_thread']} Mitem/s={r['throughput_mitems']:.0f}")
        bad = [r for r in e3c if r["block_size"] == blk and r["status"] != "completed"]
        for r in bad:
            note(f"E3c NOT COMPLETED T={r['spec'].get('cand_tile')} block={blk}: {r['status']} {r['message']}")
    a1.set_xscale("log", base=2)
    a1.set_xticks([1, 2, 4, 8])
    a1.set_xticklabels(["1", "2", "4", "8"])
    a1.set_xlabel("candidates per thread $T$")
    a1.set_ylabel("kernel time (ms)")
    a1.legend(loc="upper right")
    a1.set_title("(a) E3c: tile size, S4 switches", pad=2)
    ok = [r for r in e4 if r["status"] == "completed"]
    a2.plot([r["block_size"] for r in ok], [med(r, "compute") for r in ok], "D-", color=C_OPT, label="kernel")
    a2.plot([r["block_size"] for r in ok], [med(r, "end_to_end") for r in ok], "D--", color="#9ecae1",
            label="end-to-end")
    for r in e4:
        note(f"E4 block={r['block_size']}: status={r['status']} kernel={med(r, 'compute')} "
             f"e2e={med(r, 'end_to_end')} Mitem/s={r.get('throughput_mitems')} spec={r.get('resolved')}")
    a2.set_xscale("log", base=2)
    a2.set_xticks([64, 128, 256, 512])
    a2.set_xticklabels(["64", "128", "256", "512"])
    a2.set_xlabel("threads per block")
    a2.set_title("(b) E4: block size, defaults", pad=2)
    a2.legend(loc="upper left")
    fig.tight_layout(pad=0.2, w_pad=0.5)
    fig.savefig(FIG / "tiles.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_e2(w6):
    e2 = [r for r in w6 if r["group"] == "E2" and r["status"] == "completed"]
    seq = {(r["n_items"], r["population"]): med(r, "compute") for r in w6
           if r["group"] == "E1" and r["mode_label"] == "sequential" and r["status"] == "completed"}
    cells = sorted({(r["n_items"], r["population"]) for r in e2}, reverse=True)
    fig, axes = plt.subplots(1, len(cells), figsize=(3.45, 1.55), sharey=True)
    axes = np.atleast_1d(axes)
    styles = {("pop", "static"): ("o-", "#2166ac"), ("pop", "dynamic"): ("o--", "#67a9cf"),
              ("item", "static"): ("s-", "#b2182b"), ("item", "dynamic"): ("s--", "#ef8a62")}
    for ax, cell in zip(axes, cells):
        base = seq.get(cell)
        for (strat, sch), (mk, c) in styles.items():
            pts = []
            for r in e2:
                if (r["n_items"], r["population"]) != cell:
                    continue
                lab = r["label"].split()
                if lab[1] != strat or lab[2] != sch:
                    continue
                pts.append((r["threads_used"], med(r, "compute")))
            pts.sort()
            if base and pts:
                ax.plot([p[0] for p in pts], [base / p[1] for p in pts], mk, color=c,
                        label=f"{'population' if strat == 'pop' else 'item'}, {sch}")
                note(f"E2 N={cell[0]} P={cell[1]} {strat} {sch}: " +
                     ", ".join(f"T{t}:{v:.3f}ms S={base / v:.2f}" for t, v in pts) + f" (seq {base:.3f})")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 10, 16])
        ax.set_xticklabels(["1", "2", "4", "10", "16"])
        ax.set_xlabel("OpenMP threads")
        ax.set_title(f"N = {cell[0]:,}, P = {cell[1]:,}", pad=2)
    axes[0].set_ylabel("speedup vs. sequential")
    axes[0].legend(loc="upper left", fontsize=5.4)
    fig.tight_layout(pad=0.2, w_pad=0.4)
    fig.savefig(FIG / "openmp.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ------------------------------------------------------------- tables / log
def dump_w15(recs):
    for rec in recs:
        p = rec["params"]
        for r in rec["rows"]:
            note(f"{rec['workload']} {p} {r['mode']}: status={r['status']} valid={r['valid']} thr={r['threads']} "
                 f"comp={r['compute_median_ms']} sd={r['compute_stddev_ms']} h2d={r['h2d_ms']} d2h={r['d2h_ms']} "
                 f"e2e={r['end_to_end_ms']} S={r['speedup']} Sk={r['kernel_speedup']} E={r['efficiency']} "
                 f"gflops={r['gflops']} gbs={r['throughput_gbs']} melem={r['throughput_melems']} "
                 f"pi={r['pi_estimate']} se={r['std_error']} err={r['max_abs_error']} tol={r['tolerance']}")


def dump_w6(w6):
    counts = defaultdict(lambda: defaultdict(int))
    for r in w6:
        counts[r["group"]][r["status"]] += 1
    for g, c in counts.items():
        note(f"W6 group {g}: {dict(c)}")
    for r in w6:
        if r["group"] != "E1":
            continue
        note(f"E1 N={r['n_items']} P={r['population']} {r['mode_label']}: {r['status']} thr={r['threads_used']} "
             f"comp={med(r, 'compute')} h2d={med(r, 'h2d')} d2h={med(r, 'd2h')} e2e={med(r, 'end_to_end')} "
             f"sd={(r['timing'] or {}).get('compute', {}).get('stddev_ms')} upload={(r['timing'] or {}).get('table_upload_ms')} "
             f"Mitem/s={r.get('throughput_mitems')} err/bound={(r.get('validation') or {}).get('max_error_ratio')}")


def main():
    env, recs = load_w15()
    series = w15_series(recs)
    check_modes(series)
    w6 = load_w6()
    dump_w15(recs)
    dump_w6(w6)
    fig_scaling(series)
    fig_breakdown(series, w6)
    fig_ablation(w6)
    fig_tiles(w6)
    fig_e2(w6)
    (DATA / "tables.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
