"""Visual design: CSS for a restrained midnight theme + page header helpers."""
from __future__ import annotations

import streamlit as st

CSS = """
<style>
:root {
  --bg: #0A0E16;
  --panel: #10161F;
  --panel-2: #141B26;
  --line: rgba(148,163,184,0.14);
  --text: #D6DEEB;
  --muted: #8592A8;
  --blue: #4C8DFF;
  --cyan: #22D3EE;
  --violet: #A78BFA;
  --good: #34D399;
  --warn: #FBBF24;
  --bad: #F87171;
}
html, body, [data-testid="stAppViewContainer"] { background: var(--bg); color: var(--text); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #0C111A; border-right: 1px solid var(--line); }
[data-testid="stSidebarNav"] a span { font-size: 0.93rem; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }
h1, h2, h3, h4 { letter-spacing: -0.01em; color: #E8EDF6; }
h3 { font-size: 1.12rem !important; font-weight: 600 !important; }

/* page header */
.pcl-header { display:flex; align-items:flex-end; justify-content:space-between; gap:1rem;
  padding-bottom: 0.9rem; margin-bottom: 1.2rem; border-bottom: 1px solid var(--line); }
.pcl-eyebrow { font-size: 0.74rem; letter-spacing: .14em; text-transform: uppercase; color: var(--cyan); font-weight:600; }
.pcl-title { font-size: 1.85rem; font-weight: 650; color: #EEF2F9; margin: .15rem 0 .2rem 0; line-height:1.15; }
.pcl-sub { color: var(--muted); font-size: 0.97rem; max-width: 60rem; }

/* metric cards */
.pcl-card { background: var(--panel); border: 1px solid var(--line); border-radius: 12px;
  padding: 0.85rem 1rem; height: 100%; }
.pcl-card .lbl { color: var(--muted); font-size: .76rem; text-transform: uppercase; letter-spacing: .08em; }
.pcl-card .val { color: #F1F5FB; font-size: 1.45rem; font-weight: 640; margin-top: .2rem; line-height:1.2;
  font-variant-numeric: tabular-nums; }
.pcl-card .sub { color: var(--muted); font-size: .8rem; margin-top: .25rem; }
.pcl-card.accent-blue   { border-top: 2px solid var(--blue); }
.pcl-card.accent-cyan   { border-top: 2px solid var(--cyan); }
.pcl-card.accent-violet { border-top: 2px solid var(--violet); }
.pcl-card.accent-good   { border-top: 2px solid var(--good); }
.pcl-card.accent-warn   { border-top: 2px solid var(--warn); }
.pcl-card.accent-bad    { border-top: 2px solid var(--bad); }

/* workload cards */
.pcl-wl { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: .9rem 1rem; height:100%; }
.pcl-wl .t { font-weight: 620; color:#EEF2F9; font-size: 1rem; }
.pcl-wl .s { color: var(--cyan); font-size: .8rem; margin:.15rem 0 .45rem 0; }
.pcl-wl .d { color: var(--muted); font-size: .85rem; line-height:1.45; }

/* badges / chips */
.pcl-badge { display:inline-block; padding: .12rem .55rem; border-radius: 999px; font-size: .74rem; font-weight: 600;
  border: 1px solid var(--line); margin-right: .3rem; }
.pcl-badge.ok   { color: var(--good); border-color: rgba(52,211,153,.35); background: rgba(52,211,153,.08); }
.pcl-badge.warn { color: var(--warn); border-color: rgba(251,191,36,.35); background: rgba(251,191,36,.08); }
.pcl-badge.bad  { color: var(--bad);  border-color: rgba(248,113,113,.35); background: rgba(248,113,113,.08); }
.pcl-badge.info { color: var(--cyan); border-color: rgba(34,211,238,.3);  background: rgba(34,211,238,.07); }
.pcl-chip { display:inline-block; padding:.15rem .6rem; margin:.12rem .25rem .12rem 0; border-radius: 8px;
  background: var(--panel-2); border:1px solid var(--line); font-size:.8rem; color: var(--text); }

/* observation */
.pcl-obs { border-left: 3px solid var(--blue); background: var(--panel); padding: .6rem .9rem; border-radius: 0 10px 10px 0;
  margin-bottom: .55rem; font-size: .92rem; line-height: 1.5; }
.pcl-obs.good { border-left-color: var(--good); }
.pcl-obs.warning { border-left-color: var(--warn); }
.pcl-obs .topic { color: var(--muted); font-size: .72rem; text-transform: uppercase; letter-spacing: .09em; }

/* horizontal radios rendered as a segmented control */
div[role="radiogroup"][aria-orientation="horizontal"], div.row-widget.stRadio > div[role="radiogroup"] {
  gap: 0 !important; background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
  padding: 3px; display: inline-flex; flex-wrap: wrap; }
div[role="radiogroup"] > label { margin: 0 !important; padding: .38rem .95rem !important; border-radius: 8px;
  cursor: pointer; transition: background .12s ease; }
div[role="radiogroup"] > label:hover { background: rgba(76,141,255,.08); }
div[role="radiogroup"] > label > div:first-child { display: none !important; }   /* hide the radio dot */
div[role="radiogroup"] > label:has(input:checked) { background: rgba(76,141,255,.18);
  box-shadow: inset 0 0 0 1px rgba(76,141,255,.45); }
div[role="radiogroup"] > label:has(input:checked) p { color: #EEF2F9; font-weight: 600; }
div[role="radiogroup"] > label p { color: var(--muted); font-size: .92rem; }

/* containers, tabs, inputs */
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 12px; }
div[data-testid="stExpander"] details { border-radius: 10px; border-color: var(--line); background: var(--panel); }
button[data-baseweb="tab"] { font-size: .92rem; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; }
.stButton > button[kind="primary"] { border-radius: 10px; font-weight: 600; }
code { color: #A5D8FF; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f"""<div class="pcl-header"><div>
        <div class="pcl-eyebrow">{eyebrow}</div>
        <div class="pcl-title">{title}</div>
        <div class="pcl-sub">{subtitle}</div></div></div>""",
        unsafe_allow_html=True,
    )
