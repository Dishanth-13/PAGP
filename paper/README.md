# PAGP research paper (IIPS-CoMET 2027 submission draft)

"Kernel Time Is Not Speedup: An Experimental Comparison of Sequential, OpenMP and CUDA Implementations Across Six Workloads"

IEEE conference format (`IEEEtran`, `conference` option), six pages including references.

## Contents

| Path | What it is |
|---|---|
| `main.tex` | The complete paper (single file; bibliography inline as `thebibliography`, as in the supplied template) |
| `paper.pdf` | Compiled paper |
| `figures/` | Vector PDF figures used by the paper (plus `openmp.pdf`, a supplementary figure that is not included in the six pages) |
| `data/w1to5.json` | Raw results for workloads 1–5 (every mode, every configuration, plus environment) |
| `data/popeval_full/` | Workload 6 experiment-driver run `20261203-220041-full-e3d6d3`: 96/96 configurations, `results.jsonl` + `manifest.json` |
| `data/popeval_groups_e3c_e4/` | An earlier, independent E3c + E4 run (12 configurations), used only for the reproducibility check |
| `data/popeval_smoke/` | Two correctness smoke runs (40 configurations each, exact tables, bit-exact validation) |
| `data/tables.txt` | Every number used in the tables and text, written by `make_figures.py` with its source configuration |
| `scripts/run_benchmarks.py` | Benchmark campaign for workloads 1–5 (uses only the engine's public API) |
| `scripts/make_figures.py` | Regenerates all data figures and `data/tables.txt` from the raw records |
| `scripts/fig_architecture.py` | Draws Fig. 1 |
| `scripts/check_paper.py` | Checks citations, cross-references, figure files and leftover template text |

## Figures and tables

| Item | Content | Source |
|---|---|---|
| Fig. 1 | Platform layers | repository structure |
| Fig. 2 | Speedup vs. input size, W1–W5 (OpenMP, CUDA end-to-end, kernel-only) | `data/w1to5.json` |
| Fig. 3 | H2D / kernel / D2H share of optimized CUDA time, all six workloads | `w1to5.json`, `popeval_full` (E1) |
| Fig. 4 | W6 cumulative ablation S0–S6 | `popeval_full` (E3a) |
| Fig. 5 | W6 tile-size and block-size sweeps | `popeval_full` (E3c, E4) |
| Table I | Workloads, implementations, validation | source code and docs |
| Table II | Platform | build metadata and run manifest |
| Table III | Largest configuration of each workload | `w1to5.json`, `popeval_full` (E1) |
| Table IV | W6 execution modes, two cells | `popeval_full` (E1) |

## Reproducing

From the repository root, with the native library built (`cmd /c scripts\build.cmd Release`) and the laptop on mains power:

```powershell
python paper/scripts/run_benchmarks.py
```

```powershell
python -m engine.popeval_experiments --full
```

Copy the new run directory's `results.jsonl` and `manifest.json` to `paper/data/popeval_full/`, then:

```powershell
python paper/scripts/make_figures.py
```

```powershell
python paper/scripts/fig_architecture.py
```

## Compiling

Any TeX Live / MiKTeX installation with `IEEEtran`:

```powershell
pdflatex main.tex; pdflatex main.tex
```

The included `paper.pdf` was built with Tectonic 0.17 (XeTeX engine):

```powershell
tectonic main.tex
```

Under XeTeX the preamble switches to T1 font encoding (`\ifXeTeX\usepackage[T1]{fontenc}\fi`) so that IEEEtran's Times fonts are used; the line has no effect under pdfLaTeX. `array` and `iftex` are the only packages added to the template's list. The page size is the template's default (US letter).
