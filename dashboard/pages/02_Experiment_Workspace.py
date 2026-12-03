"""Experiment Workspace: one page for all five workloads."""
from __future__ import annotations

import streamlit as st

from engine.runner import DEFAULT_SEED
from ui import engine_state as es
from ui.components import chips, engine_status_banner, selector
from ui.execution import plan_runs, run_experiment
from ui.history import add_experiment, next_experiment_id
from ui.results import render_experiment
from ui.styling import page_header
from ui.workload_config import (HIST_BIN_PRESETS, HIST_DISTRIBUTIONS, HISTOGRAM_PRESETS, LIMITS, MATMUL_PRESETS,
                                MC_PRESETS, REDUCTION_INPUTS, REDUCTION_PRESETS, SORT_DISTRIBUTIONS,
                                SORTING_PRESETS, THREAD_PRESETS, WORKLOAD_ORDER, WORKLOADS, parse_int_list,
                                validate_config, visible_modes)

page_header("Experiment Workspace", "Configure and run an experiment",
            "Choose a workload, the implementations to compare and the inputs. Nothing runs until you press "
            "Run experiment.")

env = es.environment()
engine_status_banner(env)
if not env.engine_ok:
    st.stop()

# ------------------------------------------------------------ workload selector
titles = {k: WORKLOADS[k].title for k in WORKLOAD_ORDER}
workload = selector("Workload", list(WORKLOAD_ORDER), lambda k: titles[k], key="ws_workload",
                    default="matmul")
spec = WORKLOADS[workload]


def _fmt_count(n: int) -> str:
    for div, suf in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "k")):
        if n >= div and n % div == 0:
            return f"{n // div}{suf}"
    return f"{n:,}"


def size_picker(label: str, presets: tuple, default: list, key: str, cap: int) -> tuple[list[int], list[str]]:
    chosen = st.pills(label, presets, selection_mode="multi", default=default, key=f"{key}_presets",
                      format_func=_fmt_count)
    custom = st.text_input(f"Custom {label.lower()} (comma-separated, optional)", key=f"{key}_custom",
                           placeholder="e.g. 3000000, 12345", help=f"Whole numbers from 1 to {cap:,}.")
    extra, errors = parse_int_list(custom)
    values = sorted(set(list(chosen or []) + extra))
    return values, errors


left, right = st.columns([1.05, 1], gap="large")
cfg: dict = {}
parse_errors: list[str] = []

with left:
    with st.container(border=True):
        st.markdown(f"### {spec.title}")
        st.caption(spec.description)

        # ---------------------------------------------------- algorithms
        options = visible_modes(workload, env.cuda_available)
        hidden = [m.title for m in spec.modes if m not in options]
        mode_titles = {m.label: m.title for m in options}
        modes = st.pills("Implementations", [m.label for m in options], selection_mode="multi",
                         default=[m.label for m in options], format_func=lambda l: mode_titles[l],
                         key=f"{workload}_modes")
        if hidden:
            st.caption("Hidden because CUDA is unavailable: " + ", ".join(hidden))
        cfg["modes"] = [m.label for m in options if m.label in (modes or [])]

        # ---------------------------------------------------- inputs
        st.markdown("**Inputs**")
        if workload == "matmul":
            shape = st.radio("Matrix shape", ["Square presets", "Custom m × k · k × n"], horizontal=True,
                             key="matmul_shape")
            if shape == "Square presets":
                sizes = st.pills("Square size n (n×n·n×n)", MATMUL_PRESETS, selection_mode="multi",
                                 default=[256, 512, 1024], key="matmul_presets")
                cfg["dims"] = [(n, n, n) for n in sorted(sizes or [])]
            else:
                c1, c2, c3 = st.columns(3)
                m = c1.number_input("m (rows of A)", 1, LIMITS["matmul_dim"], 1000, key="matmul_m")
                k = c2.number_input("k (inner)", 1, LIMITS["matmul_dim"], 777, key="matmul_k")
                n = c3.number_input("n (cols of B)", 1, LIMITS["matmul_dim"], 1200, key="matmul_n")
                cfg["dims"] = [(int(m), int(n), int(k))]
        elif workload == "reduction":
            cfg["lengths"], parse_errors = size_picker("Array length", REDUCTION_PRESETS, [1_000_000, 10_000_000],
                                                       "red_len", LIMITS["reduction_n"])
            cfg["input_kind"] = st.selectbox("Input values", REDUCTION_INPUTS, key="red_input",
                                             help="random: uniform [-1, 1) from the seed; alternating: +v, −v pairs.")
        elif workload == "histogram":
            cfg["lengths"], parse_errors = size_picker("Input length", HISTOGRAM_PRESETS, [1_000_000],
                                                       "hist_len", LIMITS["histogram_n"])
            bins = st.pills("Bin count", HIST_BIN_PRESETS, selection_mode="multi", default=[256], key="hist_bins")
            custom_bins, e2 = parse_int_list(st.text_input("Custom bin counts (optional)", key="hist_bins_custom",
                                                           placeholder="e.g. 100, 4096"))
            parse_errors += e2
            cfg["bins"] = sorted(set(list(bins or []) + custom_bins))
            cfg["distributions"] = st.pills("Distribution", HIST_DISTRIBUTIONS, selection_mode="multi",
                                            default=["uniform"], key="hist_dist") or []
            st.caption("Values are int32 in [0, 1 048 575]; bin(x) = ⌊x·bins / 2²⁰⌋ (exact integer arithmetic).")
        elif workload == "sorting":
            cfg["lengths"], parse_errors = size_picker("Input length", SORTING_PRESETS, [1_000_000],
                                                       "sort_len", LIMITS["sorting_n"])
            cfg["distributions"] = st.pills("Dataset", SORT_DISTRIBUTIONS, selection_mode="multi",
                                            default=["uniform"], key="sort_dist") or []
        else:
            cfg["samples"], parse_errors = size_picker("Samples N", MC_PRESETS, [1_000_000, 100_000_000],
                                                       "mc_n", LIMITS["mc_samples"])
            if env.cuda_available and "cuda" in cfg["modes"]:
                c1, c2 = st.columns(2)
                cfg["cuda_block"] = c1.selectbox("CUDA threads per block", [0, 32, 64, 128, 256, 512, 1024],
                                                 format_func=lambda b: "default (256)" if b == 0 else str(b),
                                                 key="mc_block")
                cfg["cuda_grid"] = c2.number_input("CUDA blocks (0 = SMs × 8)", 0, 1_000_000, 0, key="mc_grid")
            else:
                cfg["cuda_block"], cfg["cuda_grid"] = 0, 0

        # ---------------------------------------------------- execution parameters
        st.markdown("**Execution**")
        max_t = env.openmp_max_threads or 1
        thread_opts = sorted({t for t in THREAD_PRESETS if t <= max_t} | {max_t})
        if "openmp" in cfg["modes"]:
            cfg["threads"] = st.pills("OpenMP threads (several = scalability sweep)", thread_opts,
                                      selection_mode="multi", default=[max_t], key=f"{workload}_threads") or []
        else:
            cfg["threads"] = []
        c1, c2 = st.columns(2)
        cfg["repetitions"] = c1.number_input("Repetitions (median reported)", 1, LIMITS["repetitions"],
                                             5, key=f"{workload}_reps")
        cfg["seed"] = c2.number_input("Random seed", 0, 2**31 - 1, DEFAULT_SEED, key=f"{workload}_seed",
                                      help="Deterministic inputs: the same seed gives identical data in every mode.")
        with st.expander("Advanced"):
            custom_warm = st.toggle("Override warm-up runs", key=f"{workload}_warm_on",
                                    help="Default: 1 CPU / 2 GPU warm-up runs, plus at least 500 ms of GPU "
                                         "warm-up so the GPU reaches its boost clock. 0 = cold measurement.")
            cfg["warmup"] = (st.number_input("Warm-up runs", 0, LIMITS["warmup"], 2, key=f"{workload}_warm")
                             if custom_warm else None)

with right:
    check = validate_config(workload, cfg, env.cuda_available)
    errors = parse_errors + check.errors
    with st.container(border=True):
        st.markdown("### Plan")
        if errors:
            for e in errors:
                st.error(e)
        else:
            plans = plan_runs(workload, cfg)
            st.markdown(f"**{len(plans)} run{'s' if len(plans) != 1 else ''}** × "
                        f"{len(cfg['modes'])} implementation{'s' if len(cfg['modes']) != 1 else ''}, "
                        f"{cfg['repetitions']} repetitions each")
            st.markdown(chips([p.label for p in plans[:12]]) + (" …" if len(plans) > 12 else ""),
                        unsafe_allow_html=True)
        for w in check.warnings:
            st.warning(w)
        st.markdown("**Implementations**")
        for m in spec.modes:
            if m.label in cfg["modes"]:
                st.markdown(f"- **{m.title}** — {m.description}")
        for note in spec.notes:
            st.caption(note)

        busy = es.run_lock().locked()
        run_clicked = st.button("Run experiment", type="primary", disabled=bool(errors) or busy,
                                use_container_width=True, icon=":material/play_arrow:")
        if busy:
            st.caption("Another experiment is running in this server; wait for it to finish.")

# ------------------------------------------------------------------ execution
if run_clicked and not errors:
    lock = es.run_lock()
    if not lock.acquire(blocking=False):
        st.warning("Another experiment is already running. Try again when it has finished.")
    else:
        try:
            history = es.history()
            exp_id = next_experiment_id(history)
            with st.status(f"Running {spec.title} ({exp_id})…", expanded=True) as status:
                bar = st.progress(0.0)
                line = st.empty()

                def progress(done: int, total: int, msg: str) -> None:
                    bar.progress(done / max(total, 1))
                    line.caption(msg)

                try:
                    record = run_experiment(workload, cfg, cuda_available=env.cuda_available,
                                            experiment_id=exp_id, engine=es.engine(), progress=progress)
                except Exception as exc:
                    status.update(label=f"{spec.title} failed", state="error")
                    st.error(f"{type(exc).__name__}: {exc}")
                    record = None
                if record is not None:
                    es.set_history(add_experiment(history, record))
                    st.session_state.setdefault("ws_last", {})[workload] = exp_id
                    st.session_state["ws_flash"] = (record["status"],
                                                    f"{spec.title} — {exp_id} finished in "
                                                    f"{record['duration_s']:.1f} s ({record['status']})")
        finally:
            lock.release()
        if st.session_state.get("ws_flash"):
            st.rerun()   # refresh sidebar counters and render the stored results cleanly

flash = st.session_state.pop("ws_flash", None)
if flash:
    (st.success if flash[0] == "ok" else st.warning)(flash[1])

# ------------------------------------------------------------------ results
last_id = st.session_state.get("ws_last", {}).get(workload)
record = next((e for e in es.history() if e["id"] == last_id), None)
st.markdown("## Results")
if record is None:
    st.info(f"No {spec.title} experiment in this session yet. Configure it above and press **Run experiment**.")
else:
    render_experiment(record, key=f"ws_{record['id']}")
