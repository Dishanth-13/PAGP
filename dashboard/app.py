"""PAGP - Parallel Computing Laboratory: Streamlit application entry point.

Launch from the repository root:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "dashboard")):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402

from ui.components import sidebar_status  # noqa: E402
from ui.engine_state import environment  # noqa: E402
from ui.styling import inject_css  # noqa: E402

st.set_page_config(page_title="PAGP — Parallel Computing Laboratory", page_icon=":material/memory:",
                   layout="wide", initial_sidebar_state="expanded")
inject_css()

PAGES = Path(__file__).resolve().parent / "pages"
st.logo(str(Path(__file__).resolve().parent / "static" / "pagp_logo.svg"), size="large")
navigation = st.navigation({
    "Laboratory": [
        st.Page(str(PAGES / "01_Overview.py"), title="Overview", icon=":material/space_dashboard:",
                default=True),
        st.Page(str(PAGES / "02_Experiment_Workspace.py"), title="Experiment Workspace",
                icon=":material/science:"),
        st.Page(str(PAGES / "03_Comparison_Studio.py"), title="Comparison Studio", icon=":material/compare_arrows:"),
        st.Page(str(PAGES / "04_Performance_Analytics.py"), title="Performance Analytics",
                icon=":material/monitoring:"),
    ],
    "Records": [
        st.Page(str(PAGES / "05_Experiment_History.py"), title="Experiment History", icon=":material/history:"),
    ],
    "Reference": [
        st.Page(str(PAGES / "06_About.py"), title="About", icon=":material/info:"),
    ],
})
sidebar_status(environment())
navigation.run()
