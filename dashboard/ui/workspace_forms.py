"""Workload-specific configuration forms of the Experiment Workspace.

Each form renders only options the engine supports (workload_config.py
mirrors the native limits) and returns the configuration dict consumed by
execution.run_experiment. Widget keys are prefixed per workload, so every
workload keeps its own configuration (see state.py).
"""
from __future__ import annotations

import streamlit as st

from engine.runner import DEFAULT_SEED

from . import state
from .engine_state import Environment
from .workload_config import (HIST_BIN_PRESETS, HIST_DISTRIBUTIONS, HISTOGRAM_PRESETS, LIMITS, MATMUL_PRESETS,
                              MC_PRESETS, POPEVAL_ITEM_PRESETS, POPEVAL_MODE3_SWITCHES, POPEVAL_OPTION_CHOICES,
                              POPEVAL_POP_PRESETS, POPEVAL_POPULATION_KINDS, POPEVAL_TABLE_KINDS,
                              REDUCTION_INPUTS, REDUCTION_PRESETS, SORT_DISTRIBUTIONS, SORTING_PRESETS,
                              THREAD_PRESETS, WORKLOADS, parse_int_list, popeval_block_limit, visible_modes)

BLOCK_CHOICES = [0, 32, 64, 128, 256, 384, 512, 640, 768, 1024]


def fmt_count(n: int) -> str:
    for div, suf in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "k")):
        if n >= div and n % div == 0:
            return f"{n // div}{suf}"
    return f"{n:,}"


def size_picker(label: str, presets: tuple, default: list, key: str, cap: int) -> tuple[list[int], list[str]]:
    chosen = state.pills(label, presets, f"{key}_presets", default, format_func=fmt_count)
    custom = state.text(f"Custom {label[0].lower() + label[1:]} (comma-separated, optional)", f"{key}_custom",
                        placeholder="e.g. 3000000, 12345", help=f"Whole numbers from 1 to {cap:,}.")
    extra, errors = parse_int_list(custom)
    return sorted(set(list(chosen or []) + extra)), errors


def implementations(workload: str, env: Environment) -> list[str]:
    spec = WORKLOADS[workload]
    options = visible_modes(workload, env.cuda_available)
    titles = {m.label: m.title for m in options}
    chosen = state.pills("Implementations", [m.label for m in options], f"{workload}_modes",
                         [m.label for m in options], format_func=lambda lbl: titles[lbl])
    hidden = [m.title for m in spec.modes if m not in options]
    if hidden:
        st.caption("Unavailable — CUDA device not usable (no CPU fallback): " + ", ".join(hidden))
    with st.expander("What each implementation does", expanded=False):
        for m in spec.modes:
            st.markdown(f"- **{m.title}**{' (GPU)' if m.is_cuda else ''} — {m.description}")
    return [m.label for m in options if m.label in chosen]


def inputs(workload: str, cfg: dict, env: Environment) -> list[str]:
    """Renders the input section, fills cfg, returns parse errors."""
    errors: list[str] = []
    if workload == "matmul":
        shape = state.segmented("Matrix shape", ["Square presets", "Custom m × k · k × n"], "matmul_shape",
                                "Square presets")
        if shape == "Square presets":
            sizes = state.pills("Square size n (n×n · n×n)", MATMUL_PRESETS, "matmul_presets", [256, 512, 1024])
            cfg["dims"] = [(n, n, n) for n in sorted(sizes)]
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                m = state.number("m (rows of A)", 1, LIMITS["matmul_dim"], "matmul_m", 1000)
            with c2:
                k = state.number("k (inner)", 1, LIMITS["matmul_dim"], "matmul_k", 777)
            with c3:
                n = state.number("n (cols of B)", 1, LIMITS["matmul_dim"], "matmul_n", 1200)
            cfg["dims"] = [(int(m), int(n), int(k))]
    elif workload == "reduction":
        cfg["lengths"], errors = size_picker("Array length", REDUCTION_PRESETS, [1_000_000, 10_000_000],
                                             "red_len", LIMITS["reduction_n"])
        cfg["input_kind"] = state.select("Input values", REDUCTION_INPUTS, "red_input", "random",
                                         help="random: uniform [-1, 1) from the seed; alternating: +v, −v pairs.")
    elif workload == "histogram":
        cfg["lengths"], errors = size_picker("Input length", HISTOGRAM_PRESETS, [1_000_000], "hist_len",
                                             LIMITS["histogram_n"])
        bins = state.pills("Bin count", HIST_BIN_PRESETS, "hist_bins", [256])
        custom_bins, e2 = parse_int_list(state.text("Custom bin counts (optional)", "hist_bins_custom",
                                                    placeholder="e.g. 100, 4096"))
        errors += e2
        cfg["bins"] = sorted(set(bins + custom_bins))
        cfg["distributions"] = state.pills("Distribution", HIST_DISTRIBUTIONS, "hist_dist", ["uniform"])
        st.caption("Values are int32 in [0, 1 048 575]; bin(x) = ⌊x·bins / 2²⁰⌋ (exact integer arithmetic).")
    elif workload == "sorting":
        cfg["lengths"], errors = size_picker("Input length", SORTING_PRESETS, [1_000_000], "sort_len",
                                             LIMITS["sorting_n"])
        cfg["distributions"] = state.pills("Dataset", SORT_DISTRIBUTIONS, "sort_dist", ["uniform"])
    elif workload == "monte_carlo":
        cfg["samples"], errors = size_picker("Samples N", MC_PRESETS, [1_000_000, 100_000_000], "mc_n",
                                             LIMITS["mc_samples"])
        st.caption("Accuracy (|π̂ − π| and the theoretical standard error 4·√(p(1−p)/N)) is reported per run.")
    elif workload == "popeval":
        cfg["items"], errors = size_picker("Items N", POPEVAL_ITEM_PRESETS, [100_000], "pe_items",
                                           LIMITS["popeval_items"])
        pops = state.pills("Population P (candidates)", POPEVAL_POP_PRESETS, "pe_pop_presets", [64])
        custom, e2 = parse_int_list(state.text("Custom population sizes (optional)", "pe_pop_custom",
                                               placeholder="e.g. 7, 512",
                                               help=f"1 to {LIMITS['popeval_population']:,}; P·N ≤ "
                                                    f"{LIMITS['popeval_cells']:,}."))
        errors += e2
        cfg["populations"] = sorted(set(pops + custom))
        c1, c2 = st.columns(2)
        with c1:
            cfg["table_kind"] = state.segmented("Tables", list(POPEVAL_TABLE_KINDS), "pe_table_kind", "realistic",
                                                format_func=lambda k: {"realistic": "Realistic (on-prem)",
                                                                       "exact": "Exact integer"}[k],
                                                help="Realistic: error-bound validation. Exact: integer-valued "
                                                     "tables, every aggregate must match bit-exactly "
                                                     "(N ≤ 786 432).")
        with c2:
            cfg["population_kind"] = state.select(
                "Population generation", list(POPEVAL_POPULATION_KINDS), "pe_pop_kind", "uniform",
                format_func=lambda k: {"uniform": "Uniform random tiers",
                                       "near_current": "Near current placement",
                                       "single_tier": "Single tier per candidate"}[k])
        st.caption("Tables use the seed; the population uses seed + 1. The compensated reference is computed "
                   "once per configuration (untimed) and every measured run is validated against it.")
    return errors


def execution(workload: str, cfg: dict, env: Environment) -> None:
    max_t = env.openmp_max_threads or 1
    thread_opts = sorted({t for t in THREAD_PRESETS if t <= max_t} | {max_t})
    if "openmp" in cfg["modes"]:
        cfg["threads"] = state.pills("OpenMP threads (several = scalability sweep)", thread_opts,
                                     f"{workload}_threads", [max_t])
    else:
        cfg["threads"] = []
        st.caption("OpenMP threads: select the OpenMP implementation to configure threads.")
    c1, c2 = st.columns(2)
    with c1:
        cfg["repetitions"] = state.number("Repetitions (median reported)", 1, LIMITS["repetitions"],
                                          f"{workload}_reps", 15 if workload == "popeval" else 5)
    with c2:
        cfg["seed"] = state.number("Random seed", 0, 2**31 - 1, f"{workload}_seed", DEFAULT_SEED,
                                   help="Deterministic inputs: the same seed gives identical data in every mode.")


def advanced(workload: str, cfg: dict, env: Environment) -> None:
    """Collapsible advanced settings; options of unselected modes are disabled, not changed."""
    with st.expander("Warm-up", expanded=False):
        custom = state.toggle("Override warm-up runs", f"{workload}_warm_on",
                              help="Default: 1 CPU / 2 GPU warm-up runs, plus at least 500 ms of GPU warm-up so "
                                   "the GPU reaches its boost clock. 0 = cold measurement.")
        runs = state.number("Warm-up runs", 0, LIMITS["warmup"], f"{workload}_warm", 2, disabled=not custom)
        cfg["warmup"] = runs if custom else None
    has_cuda_mode = any(WORKLOADS[workload].mode_by_label(m).is_cuda for m in cfg["modes"])
    if workload == "monte_carlo":
        with st.expander("CUDA launch configuration", expanded=False):
            off = not (env.cuda_available and has_cuda_mode)
            c1, c2 = st.columns(2)
            with c1:
                cfg["cuda_block"] = state.select("Threads per block", [0, 32, 64, 128, 256, 512, 1024], "mc_block",
                                                 0, format_func=lambda b: "default (256)" if b == 0 else str(b),
                                                 disabled=off)
            with c2:
                cfg["cuda_grid"] = state.number("Blocks (0 = SMs × 8)", 0, 1_000_000, "mc_grid", 0, disabled=off)
            if off:
                st.caption("Disabled: no CUDA implementation selected (or CUDA unavailable).")
                cfg["cuda_block"], cfg["cuda_grid"] = 0, 0
    if workload == "popeval":
        _popeval_advanced(cfg, env, has_cuda_mode)


def _choice(label: str, key: str, field: str, disabled: bool, help: str = "") -> int:
    return state.select(label, list(POPEVAL_OPTION_CHOICES[field]), key, 0,
                        format_func=lambda v: POPEVAL_OPTION_CHOICES[field][v], disabled=disabled,
                        help=help or None)


def _popeval_advanced(cfg: dict, env: Environment, has_cuda_mode: bool) -> None:
    opts: dict = {}
    omp_off = "openmp" not in cfg["modes"]
    with st.expander("OpenMP strategy and schedule", expanded=not omp_off):
        c1, c2 = st.columns(2)
        with c1:
            opts["omp_strategy"] = _choice("Strategy", "pe_omp_strategy", "omp_strategy", omp_off,
                                           "Population-parallel: one candidate per thread iteration (bit-identical "
                                           "to sequential). Item-parallel: 4096-item chunks, per-thread partial rows.")
        with c2:
            opts["omp_schedule"] = _choice("Schedule", "pe_omp_schedule", "omp_schedule", omp_off)
        if omp_off:
            st.caption("Disabled: OpenMP is not selected. The values are kept but not used.")
    m3 = "cuda_optimized" in cfg["modes"] and env.cuda_available
    cuda_off = not (env.cuda_available and has_cuda_mode)
    with st.expander("CUDA launch and optimization switches", expanded=m3):
        c1, c2 = st.columns(2)
        with c1:
            opts["cand_tile"] = _choice("Candidate tile T (Optimized CUDA)", "pe_tile", "cand_tile", not m3,
                                        "Candidates evaluated per thread; each item's table data is loaded once "
                                        "and reused T times from registers.")
        tile = opts["cand_tile"]
        limit = popeval_block_limit(tile) if m3 else 1024
        with c2:
            opts["cuda_block_size"] = state.select(
                "Threads per block (both CUDA modes)", BLOCK_CHOICES, "pe_block", 0, disabled=cuda_off,
                format_func=lambda b: ("default (256)" if b == 0 else str(b))
                + (f"  — exceeds T={tile or 2} register limit" if m3 and (b or 256) > limit else ""))
        c1, c2, c3 = st.columns(3)
        with c1:
            opts["layout"] = _choice("Table layout", "pe_layout", "layout", not m3)
            opts["gene_bytes"] = _choice("Gene width", "pe_genes", "gene_bytes", not m3)
        with c2:
            opts["tables"] = _choice("Tables on the device", "pe_tables", "tables", not m3,
                                     "Resident: uploaded once (reported as table upload, excluded from "
                                     "end-to-end). Re-uploaded: copied in every run (part of H2D).")
            opts["block_reduce"] = _choice("Block reduction", "pe_block_reduce", "block_reduce", not m3)
        with c3:
            opts["final_reduce"] = _choice("Final reduction", "pe_final_reduce", "final_reduce", not m3,
                                           "Two-stage is deterministic; FP64 atomics are order-dependent.")
            opts["grid_items"] = state.number("Grid blocks (0 = auto)", 0, 1_000_000, "pe_grid", 0,
                                              disabled=cuda_off,
                                              help="0 = min(⌈N / block⌉, 4 × SMs).")
        if not m3:
            st.caption("Optimization switches apply to Optimized CUDA only and are disabled because it is not "
                       "selected" + ("" if env.cuda_available else " (CUDA unavailable)") + ". Basic CUDA always "
                       "runs the fixed S0 configuration.")
    # Only the settings of selected modes are sent; disabled ones are kept in the form but not used.
    sent = {}
    if not omp_off:
        sent.update({k: opts[k] for k in ("omp_strategy", "omp_schedule")})
    if not cuda_off:
        sent.update(cuda_block_size=opts["cuda_block_size"], grid_items=opts["grid_items"])
    if m3:
        sent.update({k: opts[k] for k in POPEVAL_MODE3_SWITCHES})
    cfg["options"] = {k: int(v) for k, v in sent.items() if v}
