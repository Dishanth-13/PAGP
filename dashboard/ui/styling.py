"""Design system: colour tokens, typography and the CSS that gives PAGP its look.

One stylesheet for the whole app (injected once by app.py). Components in
components.py emit the class names defined here; pages never style
themselves. Colours match ui/charts.py.
"""
from __future__ import annotations

import html

import streamlit as st

TOKENS = {
    "bg": "#090D14",
    "surface": "#111824",
    "surface2": "#172130",
    "border": "#263345",
    "text": "#E8EEF7",
    "muted": "#94A3B8",
    "accent": "#4C8DFF",
    "gpu": "#22D3EE",
    "good": "#34D399",
    "warn": "#FBBF24",
    "bad": "#F87171",
}

CSS = """
<style>
:root {
  --bg: #090D14; --surface: #111824; --surface-2: #172130; --border: #263345;
  --text: #E8EEF7; --muted: #94A3B8; --faint: #64748B;
  --accent: #4C8DFF; --gpu: #22D3EE; --good: #34D399; --warn: #FBBF24; --bad: #F87171; --violet: #A78BFA;
  --radius: 6px;
  --font: Inter, Geist, "Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, sans-serif;
  --mono: "Geist Mono", "JetBrains Mono", "Cascadia Mono", Consolas, monospace;
}
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: var(--bg); color: var(--text); font-family: var(--font); }
[data-testid="stAppViewContainer"] p, [data-testid="stAppViewContainer"] li,
[data-testid="stAppViewContainer"] label, [data-testid="stMarkdownContainer"] { font-family: var(--font); }
[data-testid="stHeader"] { background: transparent; height: 2.4rem; }
#MainMenu, footer, [data-testid="stToolbar"] [data-testid="stToolbarActions"], [data-testid="stDecoration"] { display: none; }
.block-container, [data-testid="stMainBlockContainer"] { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1440px; }
h1, h2, h3, h4 { color: var(--text); letter-spacing: -0.012em; font-family: var(--font); }
h2 { font-size: 1.22rem !important; font-weight: 620 !important; }
h3 { font-size: 1.02rem !important; font-weight: 600 !important; }
code { color: #9CC3FF; background: var(--surface-2); border-radius: 4px; font-family: var(--mono); }
hr { border-color: var(--border) !important; }
a { color: var(--accent) !important; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: #0C121C; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] > div:first-child { width: 15.5rem; }
section[data-testid="stSidebar"] { min-width: 15.5rem !important; max-width: 15.5rem !important; }
[data-testid="stSidebarHeader"] { padding: .9rem 1rem .3rem 1rem; }
[data-testid="stSidebarHeader"] img, [data-testid="stLogo"] { height: 2.5rem !important; max-width: 13rem; }
[data-testid="stSidebarUserContent"] { padding: 0 1rem 1rem 1rem; }
[data-testid="stSidebarNav"] { padding-top: .2rem; }
[data-testid="stSidebarNavItems"] { padding: 0 .55rem; }
[data-testid="stSidebarNavLink"] { border-radius: var(--radius); padding: .32rem .65rem; margin: 1px 0;
  border-left: 2px solid transparent; }
[data-testid="stSidebarNavLink"] span { font-size: .875rem; color: var(--muted); }
[data-testid="stSidebarNavLink"]:hover { background: rgba(76,141,255,.07); }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: rgba(76,141,255,.12);
  border-left: 2px solid var(--accent); }
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: var(--text); font-weight: 600; }
[data-testid="stNavSectionHeader"] { font-size: .68rem !important; letter-spacing: .12em; text-transform: uppercase;
  color: var(--faint) !important; padding-left: .7rem; margin-top: .6rem; }
.pg-brand { display: flex; align-items: center; gap: .6rem; padding: .3rem 0 .2rem 0; }
.pg-brand .mark { width: 30px; height: 30px; border-radius: 6px; background: var(--surface-2);
  border: 1px solid var(--border); display: grid; place-items: center; font-family: var(--mono);
  font-size: .72rem; font-weight: 700; color: var(--gpu); letter-spacing: -.02em; }
.pg-brand .name { font-weight: 700; font-size: 1rem; color: var(--text); letter-spacing: .02em; line-height: 1.1; }
.pg-brand .tag { font-size: .7rem; color: var(--muted); }
.pg-sys { margin-top: .4rem; border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface);
  padding: .55rem .7rem; font-size: .76rem; }
.pg-sys .h { font-size: .64rem; letter-spacing: .12em; text-transform: uppercase; color: var(--faint);
  margin-bottom: .35rem; }
.pg-sys .r { display: flex; justify-content: space-between; align-items: center; gap: .5rem; padding: .14rem 0;
  color: var(--muted); }
.pg-sys .r > span { white-space: nowrap; flex-shrink: 0; }
.pg-sys .r b { color: var(--text); font-weight: 560; text-align: right; overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; max-width: 8.6rem; }
.dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: .35rem; vertical-align: 1px; }
.dot.ok { background: var(--good); } .dot.warn { background: var(--warn); } .dot.bad { background: var(--bad); }
.dot.off { background: var(--faint); }

/* ---------- page header ---------- */
.pg-header { padding-bottom: .85rem; margin-bottom: 1.1rem; border-bottom: 1px solid var(--border); }
.pg-eyebrow { font-size: .7rem; letter-spacing: .14em; text-transform: uppercase; color: var(--gpu); font-weight: 650; }
.pg-title { font-size: 1.6rem; font-weight: 680; color: var(--text); margin: .2rem 0 .25rem 0; line-height: 1.15;
  letter-spacing: -.02em; }
.pg-sub { color: var(--muted); font-size: .93rem; max-width: 62rem; line-height: 1.5; }

/* ---------- section label ---------- */
.pg-section { display: flex; align-items: baseline; gap: .6rem; margin: 1.3rem 0 .55rem 0; }
.pg-section .n { font-family: var(--mono); font-size: .7rem; color: var(--faint); }
.pg-section .t { font-size: .78rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted);
  font-weight: 650; }
.pg-section .rule { flex: 1; height: 1px; background: var(--border); }

/* ---------- metric tiles ---------- */
.pg-metric { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: .7rem .85rem .75rem .85rem; height: 100%; position: relative; }
.pg-metric::before { content: ""; position: absolute; left: 0; top: .7rem; bottom: .7rem; width: 2px;
  background: var(--tone, var(--accent)); border-radius: 2px; }
.pg-metric .l { color: var(--muted); font-size: .7rem; text-transform: uppercase; letter-spacing: .09em; font-weight: 600; }
.pg-metric .v { color: var(--text); font-size: 1.42rem; font-weight: 680; margin-top: .22rem; line-height: 1.15;
  font-variant-numeric: tabular-nums; letter-spacing: -.01em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pg-metric .v small { font-size: .78rem; color: var(--muted); font-weight: 500; margin-left: .2rem; }
.pg-metric .s { color: var(--muted); font-size: .76rem; margin-top: .25rem; line-height: 1.35; }
.tone-accent { --tone: var(--accent); } .tone-gpu { --tone: var(--gpu); } .tone-good { --tone: var(--good); }
.tone-warn { --tone: var(--warn); } .tone-bad { --tone: var(--bad); } .tone-muted { --tone: var(--faint); }
.tone-violet { --tone: var(--violet); }

/* ---------- panels / key-value ---------- */
.pg-panel { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: .85rem 1rem; }
.pg-kv { display: grid; grid-template-columns: max-content 1fr; gap: .28rem 1rem; font-size: .84rem; }
.pg-kv .k { color: var(--muted); } .pg-kv .v { color: var(--text); font-variant-numeric: tabular-nums; word-break: break-word; }

/* ---------- workload cards ---------- */
.pg-wl { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: .85rem .95rem .8rem .95rem; min-height: 15.6rem; display: flex; flex-direction: column; }
.pg-wl .i { font-family: var(--mono); font-size: .68rem; color: var(--faint); }
.pg-wl .t { font-weight: 640; color: var(--text); font-size: .98rem; margin: .1rem 0 .1rem 0; }
.pg-wl .s { color: var(--gpu); font-size: .76rem; font-family: var(--mono); margin-bottom: .45rem; }
.pg-wl .d { color: var(--muted); font-size: .8rem; line-height: 1.45; flex: 1; }
.pg-wl .m { margin-top: .55rem; display: flex; flex-wrap: wrap; gap: .25rem; }

/* ---------- tags ---------- */
.pg-tag { display: inline-flex; align-items: center; padding: .08rem .45rem; border-radius: 4px; font-size: .7rem;
  font-weight: 600; border: 1px solid var(--border); color: var(--muted); background: var(--surface-2);
  margin: 0 .25rem .2rem 0; white-space: nowrap; }
.pg-tag.cpu { color: #B8C7DD; } .pg-tag.gpu { color: var(--gpu); border-color: rgba(34,211,238,.3); }
.pg-tag.ok { color: var(--good); border-color: rgba(52,211,153,.32); background: rgba(52,211,153,.06); }
.pg-tag.warn { color: var(--warn); border-color: rgba(251,191,36,.32); background: rgba(251,191,36,.06); }
.pg-tag.bad { color: var(--bad); border-color: rgba(248,113,113,.32); background: rgba(248,113,113,.06); }
.pg-tag.info { color: var(--accent); border-color: rgba(76,141,255,.32); background: rgba(76,141,255,.07); }
.pg-chip { display: inline-block; padding: .1rem .5rem; margin: .1rem .25rem .1rem 0; border-radius: 4px;
  background: var(--surface-2); border: 1px solid var(--border); font-size: .76rem; color: var(--text);
  font-family: var(--mono); }

/* ---------- observation ---------- */
.pg-obs { border: 1px solid var(--border); border-left: 2px solid var(--accent); background: var(--surface);
  padding: .6rem .85rem; border-radius: 0 var(--radius) var(--radius) 0; margin-bottom: .5rem; font-size: .88rem; line-height: 1.5; }
.pg-obs.good { border-left-color: var(--good); } .pg-obs.warning { border-left-color: var(--warn); }
.pg-obs .topic { color: var(--muted); font-size: .66rem; text-transform: uppercase; letter-spacing: .1em; font-weight: 650; }
.pg-obs .ev { color: var(--faint); font-size: .74rem; margin-top: .25rem; font-family: var(--mono); }

/* ---------- empty state ---------- */
.pg-empty { border: 1px dashed var(--border); border-radius: var(--radius); padding: 1.2rem 1.1rem; color: var(--muted);
  font-size: .88rem; background: rgba(17,24,36,.5); }
.pg-empty b { color: var(--text); font-weight: 600; display: block; margin-bottom: .2rem; }

/* ---------- plan ---------- */
.pg-plan-row { display: flex; justify-content: space-between; padding: .3rem 0; border-bottom: 1px solid rgba(38,51,69,.6);
  font-size: .84rem; }
.pg-plan-row:last-child { border-bottom: 0; }
.pg-plan-row .k { color: var(--muted); } .pg-plan-row .v { color: var(--text); font-weight: 560; text-align: right;
  font-variant-numeric: tabular-nums; }

/* ---------- streamlit widgets ---------- */
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: var(--radius); }
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div > [data-testid="stVerticalBlock"]) { border-color: var(--border); }
div[data-testid="stExpander"] details { border-radius: var(--radius); border-color: var(--border); background: var(--surface); }
div[data-testid="stExpander"] summary p { font-size: .88rem; font-weight: 560; }
button[data-baseweb="tab"] p { font-size: .86rem; }
div[data-baseweb="tab-list"] { gap: .2rem; border-bottom: 1px solid var(--border); }
div[data-baseweb="tab-highlight"] { background: var(--accent); }
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: var(--radius); }
.stButton > button, .stDownloadButton > button, [data-testid="stPageLink"] a { border-radius: var(--radius);
  font-weight: 560; border-color: var(--border); }
.stButton > button[kind="primary"] { background: var(--accent); border-color: var(--accent); color: #fff; }
.stButton > button[kind="primary"]:hover { background: #3D7CF0; border-color: #3D7CF0; }
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] { border-radius: var(--radius) !important; }
[data-testid="stWidgetLabel"] p { font-size: .8rem; color: var(--muted); font-weight: 550; }
[data-testid="stCaptionContainer"] { color: var(--faint); }
[data-testid="stAlert"] { border-radius: var(--radius); }

/* dropdown menus */
[data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul[role="listbox"] {
  background: var(--surface-2) !important; border: 1px solid var(--border); border-radius: var(--radius); }
[data-baseweb="popover"] li[role="option"]:hover, [data-baseweb="popover"] li[aria-selected="true"] {
  background: rgba(76,141,255,.14) !important; }

/* pills / segmented controls: squared, compact */
[data-testid="stButtonGroup"] button { border-radius: 5px !important; padding: .18rem .7rem !important; min-height: 1.9rem; }
[data-testid="stButtonGroup"] button p { font-size: .82rem; }

/* horizontal radio rendered as a segmented control (workload selector etc.) */
div[role="radiogroup"][aria-orientation="horizontal"], div.row-widget.stRadio > div[role="radiogroup"] {
  gap: 0 !important; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 3px; display: inline-flex; flex-wrap: wrap; }
div[role="radiogroup"] > label { margin: 0 !important; padding: .34rem .85rem !important; border-radius: 4px;
  cursor: pointer; transition: background .1s ease; }
div[role="radiogroup"] > label:hover { background: rgba(76,141,255,.07); }
div[role="radiogroup"] > label > div:first-child { display: none !important; }
div[role="radiogroup"] > label:has(input:checked) { background: rgba(76,141,255,.16);
  box-shadow: inset 0 0 0 1px rgba(76,141,255,.5); }
div[role="radiogroup"] > label:has(input:checked) p { color: var(--text); font-weight: 600; }
div[role="radiogroup"] > label p { color: var(--muted); font-size: .86rem; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f"""<div class="pg-header"><div class="pg-eyebrow">{html.escape(eyebrow)}</div>
        <div class="pg-title">{html.escape(title)}</div>
        <div class="pg-sub">{subtitle}</div></div>""",
        unsafe_allow_html=True,
    )


def section(title: str, number: str = "") -> None:
    """Section label with an optional step number and a hairline rule."""
    n = f'<span class="n">{html.escape(number)}</span>' if number else ""
    st.markdown(f'<div class="pg-section">{n}<span class="t">{html.escape(title)}</span>'
                f'<span class="rule"></span></div>', unsafe_allow_html=True)
