"""Fig. 1: PAGP layered architecture (vector PDF). Drawn from the repository layout."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 6.5, "pdf.fonttype": 42})

fig, ax = plt.subplots(figsize=(3.45, 2.55))
ax.set_xlim(0, 100)
ax.set_ylim(0, 74)
ax.axis("off")


def box(x, y, w, h, title, body="", fc="#eef2f8", ec="#33415c", bold=True, fs=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=fs,
            fontweight="bold" if bold else "normal")
    if body:
        ax.text(x + w / 2, y + h - 7.0, body, ha="center", va="top", fontsize=5.4, linespacing=1.12)


def arrow(x0, y0, x1, y1, text=""):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#33415c", shrinkA=0, shrinkB=0))
    if text:
        ax.text((x0 + x1) / 2 + 1.2, (y0 + y1) / 2, text, fontsize=5.6, va="center", color="#33415c")


# Presentation / orchestration
box(1, 60, 47, 13, "Streamlit dashboard", "workspace, comparison, history\n(optional front end)", fc="#f4f4f4")
box(52, 60, 47, 13, "Experiment driver (W6)", "E1-E4 matrix, JSONL records,\nmanifest, resume checks", fc="#f4f4f4")
box(1, 43, 98, 13, "Python orchestration (engine/)",
    "deterministic inputs → independent reference → every mode\n"
    "→ validation, speedup, efficiency, throughput",
    fc="#e8f1ea", ec="#2e5d3a")
arrow(24.5, 60, 24.5, 56.2)
arrow(75.5, 60, 75.5, 56.2)
# C API
box(1, 31, 98, 8.5, "Stable C API pcl_api.h (ctypes; fixed-width structs; status codes)",
    "", fc="#fff6e0", ec="#8a6100", fs=6.0)
arrow(50, 43, 50, 39.7, "one call per benchmark")
# Native engine
ax.add_patch(FancyBboxPatch((1, 1), 98, 26.5, boxstyle="round,pad=0.25,rounding_size=1.2",
                            fc="white", ec="#33415c", lw=0.7))
ax.text(50, 26.3, "Native engine pcl_core.dll (C++17 / CUDA 12.6, sm_86)", ha="center", va="top",
        fontsize=6.3, fontweight="bold")
arrow(50, 31, 50, 27.9)
cols = [("Sequential", "C++17, one core\n(speedup baseline)", "#eef2f8"),
        ("OpenMP", "parallel for,\nprivate partials", "#eef2f8"),
        ("CUDA basic", "straightforward\nkernels", "#e6f4f7"),
        ("CUDA opt.", "tiling, shuffles,\nresidency", "#e6f4f7")]
for i, (t, b, c) in enumerate(cols):
    box(3 + i * 24, 9.5, 22, 12.5, t, b, fc=c, fs=6.0)
ax.text(50, 6.2, "shared: timing loops (chrono / CUDA events), statistics, validation, counter-based RNG",
        ha="center", va="center", fontsize=5.3)
ax.text(50, 2.9, "six workloads: matmul, reduction, histogram, sorting, Monte Carlo π, population fitness",
        ha="center", va="center", fontsize=5.3, style="italic")
fig.savefig(OUT / "architecture.pdf", bbox_inches="tight", pad_inches=0.02)
print("wrote", OUT / "architecture.pdf")
