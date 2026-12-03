"""Experiment Workspace: one adaptive page for all six workloads."""
from __future__ import annotations

import streamlit as st

from ui import engine_state as es
from ui import workspace_forms as forms
from ui.components import chips, engine_status_banner, mode_tags, plan_rows, selector
from ui.execution import plan_runs, run_experiment
from ui.history import add_experiment, next_experiment_id
from ui.results import render_experiment
from ui.styling import page_header, section
from ui.workload_config import WORKLOAD_ORDER, WORKLOADS, validate_config

page_header("Experiment Workspace", "Configure and run an experiment",
            "Pick a workload, the implementations to compare and the inputs. The plan on the right is checked "
            "against the engine's limits before anything runs; nothing runs until you press "
            "<b>Run experiment</b>.")

env = es.environment()
engine_status_banner(env)
if not env.engine_ok:
    st.stop()

# ------------------------------------------------------------ 1. workload
titles = {k: WORKLOADS[k].title for k in WORKLOAD_ORDER}
workload = selector("Workload", list(WORKLOAD_ORDER), lambda k: titles[k], key="ws_workload", default="matmul")
spec = WORKLOADS[workload]

left, right = st.columns([1.75, 1], gap="large")
cfg: dict = {}
with left:
    with st.container(border=True):
        section("Workload", "01")
        st.markdown(f"<div style='font-size:1.08rem;font-weight:640'>{spec.title}</div>"
                    f"<div style='color:var(--gpu);font-family:var(--mono);font-size:.78rem;margin:.1rem 0 .35rem'>"
                    f"{spec.short}</div><div style='color:var(--muted);font-size:.86rem;line-height:1.5'>"
                    f"{spec.description}</div>", unsafe_allow_html=True)
        st.markdown(mode_tags(spec.modes, env.cuda_available), unsafe_allow_html=True)

        section("Implementations", "02")
        cfg["modes"] = forms.implementations(workload, env)

        section("Input configuration", "03")
        parse_errors = forms.inputs(workload, cfg, env)

        section("Execution settings", "04")
        forms.execution(workload, cfg, env)

        section("Advanced configuration", "05")
        forms.advanced(workload, cfg, env)

# ------------------------------------------------------------ plan + run
with right:
    check = validate_config(workload, cfg, env.cuda_available)
    errors = parse_errors + check.errors
    with st.container(border=True):
        section("Experiment plan", "06")
        if errors:
            for e in errors:
                st.error(e)
        else:
            plans = plan_runs(workload, cfg)
            n_modes = len(cfg["modes"])
            reps = int(cfg["repetitions"])
            rows = [("Workload", spec.title),
                    ("Configurations", f"{len(plans)}"),
                    ("Implementations", f"{n_modes}"),
                    ("Measured runs", f"{len(plans) * n_modes * reps:,}  ({reps} reps each)"),
                    ("Warm-up", "default (1 CPU / 2 GPU + ≥ 500 ms)" if cfg.get("warmup") is None
                     else f"{cfg['warmup']} run(s)"),
                    ("Seed", f"{cfg['seed']}")]
            if cfg.get("threads"):
                rows.append(("OpenMP threads", ", ".join(str(t) for t in cfg["threads"])))
            if workload == "popeval":
                rows.append(("Tables / population", f"{cfg['table_kind']} / {cfg['population_kind']}"))
                if cfg.get("options"):
                    rows.append(("Switches", ", ".join(f"{k}={v}" for k, v in cfg["options"].items())))
                else:
                    rows.append(("Switches", "mode defaults"))
            plan_rows(rows)
            st.markdown("<div style='margin-top:.55rem'></div>" + chips([p.label for p in plans[:10]])
                        + (" …" if len(plans) > 10 else ""), unsafe_allow_html=True)
        for w in check.warnings:
            st.warning(w)
        for note in spec.notes:
            st.caption(note)
        busy = es.run_lock().locked()
        run_clicked = st.button("Run experiment", type="primary", disabled=bool(errors) or busy,
                                use_container_width=True, icon=":material/play_arrow:")
        if busy:
            st.caption("Another experiment is running in this server; wait for it to finish.")
        if not env.cuda_available:
            st.caption("CUDA implementations are unavailable on this machine and are not offered. A CUDA mode is "
                       "never replaced by a CPU run.")

# ------------------------------------------------------------ execution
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
            st.rerun()   # refresh the sidebar counters and render the stored results cleanly

# ------------------------------------------------------------ 7. results
section("Results", "07")
flash = st.session_state.pop("ws_flash", None)
if flash:
    (st.success if flash[0] == "ok" else st.warning)(flash[1])
last_id = st.session_state.get("ws_last", {}).get(workload)
record = next((e for e in es.history() if e["id"] == last_id), None)
if record is None:
    st.markdown(f'<div class="pg-empty"><b>No {spec.title} result in this session yet</b>Configure the '
                f'experiment above and press Run experiment. Results, validation and charts appear here.</div>',
                unsafe_allow_html=True)
else:
    render_experiment(record, key=f"ws_{record['id']}")
