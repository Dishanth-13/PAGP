"""Experiment History: session experiments and Workload 6 experiment-driver runs."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import streamlit as st

from ui import driver_runs
from ui import engine_state as es
from ui.components import badge, empty_state, kv_panel
from ui.history import filter_history, flatten, summary_table, to_csv
from ui.results import render_experiment
from ui.styling import page_header, section
from ui.workload_config import WORKLOAD_ORDER, WORKLOADS

page_header("Experiment History", "Experiment records",
            "Session experiments from the workspace (kept in this browser session, no database; export them as "
            "CSV) and the Workload 6 experiment-driver runs stored under <code>results/popeval/</code>. Inputs "
            "are never stored — only configurations and measured metrics.")

history = es.history()
tab_session, tab_driver = st.tabs([f"Session experiments ({len(history)})", "Experiment-driver runs"])

# ============================================================ session
with tab_session:
    if not history:
        empty_state("Experiments you run in the Experiment Workspace are listed here with their configuration, "
                    "validation and timings.", "pages/02_Experiment_Workspace.py", "Run an experiment",
                    title="The session history is empty")
    else:
        flat = flatten(history)
        c1, c2, c3 = st.columns(3)
        w_opts = ["all"] + [w for w in WORKLOAD_ORDER if filter_history(history, w)]
        wf = c1.selectbox("Workload", w_opts, key="hist_filter",
                          format_func=lambda k: "All workloads" if k == "all" else WORKLOADS[k].title)
        mode_opts = sorted(flat["mode"].dropna().unique())
        mf = c2.multiselect("Execution mode", mode_opts, key="hist_modes", placeholder="All modes")
        vf = c3.selectbox("Validation", ["all", "all valid", "has invalid / failed", "has not-run modes"],
                          key="hist_valid")

        def keep(e: dict) -> bool:
            if wf != "all" and e["workload"] != wf:
                return False
            rows = [r for run in e["runs"] for r in run["rows"]]
            if mf and not any(r["mode"] in mf for r in rows):
                return False
            ran = [r for r in rows if r["status"] in ("OK", "VALIDATION_FAILED")]
            if vf == "all valid" and not (ran and all(r.get("valid") for r in ran) and len(ran) == len(rows)):
                return False
            if vf == "has invalid / failed" and not (any(r.get("valid") is False for r in ran) or e["errors"]):
                return False
            if vf == "has not-run modes" and not any(r["status"] not in ("OK", "VALIDATION_FAILED") for r in rows):
                return False
            return True

        items = [e for e in reversed(history) if keep(e)]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        a, b, c, _ = st.columns([1, 1, 1, 2])
        a.download_button("Export CSV", to_csv(items), file_name=f"pagp_results_{wf}_{stamp}.csv", mime="text/csv",
                          icon=":material/download:", use_container_width=True, disabled=not items,
                          help="One row per experiment × run × implementation. Missing metrics are empty cells.")
        b.download_button("Export JSON", json.dumps(items, indent=1, default=str),
                               file_name=f"pagp_experiments_{stamp}.json", mime="application/json",
                               icon=":material/data_object:", use_container_width=True, disabled=not items)
        if c.button("Clear history…", icon=":material/delete:", use_container_width=True):
            st.session_state["hist_confirm_clear"] = True

        if st.session_state.get("hist_confirm_clear"):
            with st.container(border=True):
                st.warning(f"Remove all {len(history)} experiment(s) from this session? This cannot be undone — "
                           "export a CSV first if you want to keep the results.")
                x, y, _ = st.columns([1, 1, 3])
                if x.button("Yes, clear history", type="primary", use_container_width=True):
                    es.set_history([])
                    st.session_state.pop("ws_last", None)
                    st.session_state["hist_confirm_clear"] = False
                    st.rerun()
                if y.button("Cancel", use_container_width=True):
                    st.session_state["hist_confirm_clear"] = False
                    st.rerun()

        section(f"Experiments ({len(items)} of {len(history)})")
        if not items:
            st.info("No experiment matches the filters.")
        table = summary_table(items)
        event = st.dataframe(table, hide_index=True, use_container_width=True, on_select="rerun",
                             selection_mode="multi-row", key=f"hist_table_{wf}",
                             column_config={"Best speedup": st.column_config.NumberColumn(format="%.2f×"),
                                            "Fastest e2e (ms)": st.column_config.NumberColumn(format="%.4g"),
                                            "Duration (s)": st.column_config.NumberColumn(format="%.1f")})
        selected_ids = [table.iloc[i]["ID"] for i in event.selection.rows] if event and event.selection else []
        if selected_ids:
            sel = [e for e in items if e["id"] in selected_ids]
            workloads = {e["workload"] for e in sel}
            if len(workloads) > 1:
                st.warning("The selected experiments belong to different workloads; select one workload to compare.")
            elif st.button(f"Compare {len(sel)} selected in Comparison Studio", type="primary",
                           icon=":material/compare_arrows:"):
                st.session_state["compare_preselect"] = {"workload": workloads.pop(), "ids": selected_ids}
                st.switch_page("pages/03_Comparison_Studio.py")
        else:
            st.caption("Click column headers to sort. Select rows to compare them in the Comparison Studio.")

        section("Details")
        for e in items:
            with st.expander(f"{e['id']} · {e['workload_title']} · {e['created']} · {e['status']}"):
                t1, t2 = st.tabs(["Results", "Complete configuration"])
                with t1:
                    render_experiment(e, key=f"hist_{e['id']}")
                with t2:
                    st.json({k: v for k, v in e.items() if k != "runs"} |
                            {"runs": [{k: v for k, v in r.items() if k not in ("rows", "traceback")}
                                      | {"extra": {k: v for k, v in r.get("extra", {}).items() if k != "counts"}}
                                      for r in e["runs"]]}, expanded=False)

# ============================================================ driver runs
with tab_driver:
    runs = driver_runs.list_runs()
    if not runs:
        empty_state("Run the Workload 6 experiment driver, e.g. "
                    "python -m engine.popeval_experiments --smoke  or  --group E3c E4. Its records appear here.",
                    title="No experiment-driver runs in results/popeval/")
        st.stop()
    kinds = st.pills("Kind", ["groups", "full", "smoke", "custom"], selection_mode="multi",
                     default=["groups", "full", "smoke"], key="hist_driver_kinds")
    shown = [r for r in runs if r["kind"] in (kinds or [])]
    import pandas as pd
    table = pd.DataFrame([{
        "Run ID": r["run_id"], "Kind": r["kind"], "Groups": ", ".join(r["groups"]), "Status": r["status"],
        "Records": r["records"], "Planned": r["planned"],
        "Completed": r["counts"].get("completed", 0),
        "Not completed": sum(v for k, v in r["counts"].items() if k != "completed"),
        "Created": datetime.fromtimestamp(r["created"]).strftime("%Y-%m-%d %H:%M:%S") if r["created"] else "",
        "Commit": r["commit"] + (" (dirty)" if r["dirty_tree"] else ""), "GPU": r["gpu"] or "—",
        "S5 tile": r["s5_tile"]} for r in shown])
    ev = st.dataframe(table, hide_index=True, use_container_width=True, on_select="rerun",
                      selection_mode="single-row", key="hist_driver_table")
    pick = ev.selection.rows[0] if ev and ev.selection and ev.selection.rows else (0 if shown else None)
    if pick is None:
        st.info("No run of the selected kind.")
        st.stop()
    run = shown[pick]
    manifest = driver_runs.load_manifest(run["path"])
    recs = driver_runs.records(run["path"])
    section("Selected run")
    st.markdown(f'<span class="pg-chip">{run["run_id"]}</span>' + badge(run["kind"], "info") + badge(run["status"], "ok" if run["status"] == "complete" else "warn")
                + (badge("dirty working tree", "warn") if run["dirty_tree"] else "")
                + (badge("correctness only", "info") if run["kind"] == "smoke" else ""), unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.4], gap="large")
    with c1:
        env = manifest.get("environment", {})
        gpu = env.get("gpu", {})
        kv_panel([("Commit", f"{(env.get('git') or {}).get('commit', '')[:10]} on "
                             f"{(env.get('git') or {}).get('branch')}"),
                  ("CPU", f"{(env.get('cpu') or {}).get('model')} · {(env.get('cpu') or {}).get('physical_cores')}C/"
                          f"{(env.get('cpu') or {}).get('logical_cores')}T"),
                  ("GPU", f"{gpu.get('name', 'unavailable')} · CC {gpu.get('compute_capability', '—')}"),
                  ("Build", f"API v{(env.get('build') or {}).get('api_version')} · "
                            f"{(env.get('build') or {}).get('build_type')} · CUDA {(env.get('build') or {}).get('nvcc_version')}"),
                  ("Matrix hash", manifest.get("matrix_hash", "")),
                  ("S5 tile", str(manifest.get("s5_tile")))], "Provenance")
    with c2:
        gs = manifest.get("groups", {})
        st.dataframe(pd.DataFrame([{"Group": g, "State": v["state"], "Total": v["total"],
                                    **{k: n for k, n in v["counts"].items()}, "Missing": len(v["missing"])}
                                   for g, v in gs.items()]), hide_index=True, use_container_width=True)
        csv_path = Path(run["path"]) / "results.csv"
        if csv_path.is_file():
            st.download_button("Download results.csv", csv_path.read_bytes(), file_name=f"{run['run_id']}.csv",
                               mime="text/csv", icon=":material/download:")
    cols = ["group", "label", "status", "mode_label", "n_items", "population", "table_kind", "threads_used",
            "block_size", "compute_median_ms", "h2d_median_ms", "d2h_median_ms", "end_to_end_median_ms",
            "table_upload_ms", "throughput_mitems", "valid", "max_error_ratio", "regs_per_thread", "message"]
    st.dataframe(recs[[c for c in cols if c in recs]], hide_index=True, use_container_width=True,
                 column_config={"compute_median_ms": st.column_config.NumberColumn("compute ms", format="%.3f"),
                                "end_to_end_median_ms": st.column_config.NumberColumn("e2e ms", format="%.3f"),
                                "h2d_median_ms": st.column_config.NumberColumn("H2D ms", format="%.3f"),
                                "d2h_median_ms": st.column_config.NumberColumn("D2H ms", format="%.3f"),
                                "throughput_mitems": st.column_config.NumberColumn("Mitem/s", format="%.0f")})
    with st.expander("Manifest (complete)"):
        st.json(manifest, expanded=False)
