"""Experiment History: browse, filter, export and clear this session's runs."""
from __future__ import annotations

from datetime import datetime

import streamlit as st

from ui import engine_state as es
from ui.components import empty_state, selector
from ui.history import filter_history, summary_table, to_csv
from ui.results import render_experiment
from ui.styling import page_header
from ui.workload_config import WORKLOAD_ORDER, WORKLOADS

page_header("Experiment History", "Everything run in this session",
            "Experiments are kept in this browser session only (no database). Inputs are never stored — "
            "only configurations and measured metrics.")

history = es.history()
if not history:
    empty_state("The history is empty.", "pages/02_Experiment_Workspace.py", "Run an experiment")
    st.stop()

c1, c2, c3 = st.columns([1.4, 1, 1])
options = ["all"] + [w for w in WORKLOAD_ORDER if filter_history(history, w)]
with c1:
    workload = selector("Filter", options, lambda k: "All workloads" if k == "all" else WORKLOADS[k].title,
                        key="hist_filter", default="all")
items = list(reversed(filter_history(history, workload or "all")))

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
c2.download_button("Export CSV", to_csv(items), file_name=f"pcl_results_{workload or 'all'}_{stamp}.csv",
                   mime="text/csv", icon=":material/download:", use_container_width=True,
                   help="One row per experiment × run × implementation. Missing metrics are empty cells.")


if c3.button("Clear history…", icon=":material/delete:", use_container_width=True):
    st.session_state["hist_confirm_clear"] = True

if st.session_state.get("hist_confirm_clear"):
    with st.container(border=True):
        st.warning(f"Remove all {len(history)} experiment(s) from this session? This cannot be undone — "
                   "export a CSV first if you want to keep the results.")
        a, b, _ = st.columns([1, 1, 3])
        if a.button("Yes, clear history", type="primary", use_container_width=True):
            es.set_history([])
            st.session_state.pop("ws_last", None)
            st.session_state["hist_confirm_clear"] = False
            st.rerun()
        if b.button("Cancel", use_container_width=True):
            st.session_state["hist_confirm_clear"] = False
            st.rerun()

st.markdown("### Experiments")
table = summary_table(items)
event = st.dataframe(table, hide_index=True, use_container_width=True, on_select="rerun",
                     selection_mode="multi-row", key=f"hist_table_{workload}")
selected_ids = [table.iloc[i]["ID"] for i in event.selection.rows] if event and event.selection else []

if selected_ids:
    sel = [e for e in items if e["id"] in selected_ids]
    workloads = {e["workload"] for e in sel}
    if len(workloads) > 1:
        st.warning("Selected experiments belong to different workloads; pick one workload to compare.")
    elif st.button(f"Compare {len(sel)} selected in Comparison Studio", type="primary",
                   icon=":material/compare:"):
        st.session_state["compare_preselect"] = {"workload": workloads.pop(), "ids": selected_ids}
        st.switch_page("pages/03_Comparison_Studio.py")
else:
    st.caption("Select rows to compare them in the Comparison Studio.")

st.markdown("### Details")
for e in items:
    with st.expander(f"{e['id']} · {e['workload_title']} · {e['created']} · {e['status']}"):
        render_experiment(e, key=f"hist_{e['id']}")
