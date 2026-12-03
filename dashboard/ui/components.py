"""Reusable Streamlit components (all styling comes from styling.py)."""
from __future__ import annotations

import html
from typing import Iterable, Optional

import streamlit as st

from .analysis import Observation
from .engine_state import Environment

_TONES = {"blue": "accent", "accent": "accent", "cyan": "gpu", "gpu": "gpu", "violet": "violet",
          "good": "good", "warn": "warn", "bad": "bad", "muted": "muted"}


def fmt(value, spec: str = ".3g", suffix: str = "", missing: str = "—") -> str:
    """Formats a metric; missing values are shown as '—', never as 0."""
    if value is None:
        return missing
    try:
        if value != value:   # NaN
            return missing
    except TypeError:
        pass
    return f"{format(value, spec)}{suffix}"


def fmt_bytes(n) -> str:
    if n is None or n != n:
        return "—"
    for unit, div in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= div:
            return f"{n / div:.3g} {unit}"
    return f"{int(n)} B"


def metric_card(label: str, value: str, sub: str = "", accent: str = "blue", unit: str = "") -> None:
    tone = _TONES.get(accent, "accent")
    u = f"<small>{html.escape(unit)}</small>" if unit else ""
    st.markdown(
        f"""<div class="pg-metric tone-{tone}"><div class="l">{html.escape(label)}</div>
        <div class="v" title="{html.escape(value)}">{html.escape(value)}{u}</div>
        <div class="s">{html.escape(sub)}</div></div>""",
        unsafe_allow_html=True,
    )


def metric_row(items: list[tuple]) -> None:
    """items: (label, value, sub, accent[, unit]) per column."""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            metric_card(*item)


def badge(text: str, kind: str = "info") -> str:
    return f'<span class="pg-tag {kind}">{html.escape(text)}</span>'


def tags(items: Iterable[tuple[str, str]]) -> str:
    return "".join(badge(t, k) for t, k in items)


def chips(items: list[str]) -> str:
    return "".join(f'<span class="pg-chip">{html.escape(str(i))}</span>' for i in items)


def kv_panel(pairs: list[tuple[str, str]], title: str = "") -> None:
    rows = "".join(f'<div class="k">{html.escape(k)}</div><div class="v">{html.escape(str(v))}</div>'
                   for k, v in pairs)
    head = f'<div class="pg-section" style="margin-top:0"><span class="t">{html.escape(title)}</span></div>' \
        if title else ""
    st.markdown(f'<div class="pg-panel">{head}<div class="pg-kv">{rows}</div></div>', unsafe_allow_html=True)


def plan_rows(pairs: list[tuple[str, str]]) -> None:
    st.markdown("".join(f'<div class="pg-plan-row"><span class="k">{html.escape(k)}</span>'
                        f'<span class="v">{html.escape(str(v))}</span></div>' for k, v in pairs),
                unsafe_allow_html=True)


def observation(obs: Observation) -> None:
    ev = f'<div class="ev">{html.escape(obs.evidence)}</div>' if getattr(obs, "evidence", "") else ""
    st.markdown(
        f"""<div class="pg-obs {obs.kind}"><div class="topic">{html.escape(obs.topic)}</div>
        {html.escape(obs.text)}{ev}</div>""",
        unsafe_allow_html=True,
    )


def empty_state(text: str, link_page: Optional[str] = None, link_label: str = "", title: str = "") -> None:
    t = f"<b>{html.escape(title)}</b>" if title else ""
    st.markdown(f'<div class="pg-empty">{t}{html.escape(text)}</div>', unsafe_allow_html=True)
    if link_page:
        st.page_link(link_page, label=link_label, icon=":material/arrow_forward:")


def engine_status_banner(env: Environment, compact: bool = False) -> None:
    """Native engine + CUDA status, from the actual probe."""
    if not env.engine_ok:
        st.error(f"Native engine not loaded: {env.engine_error}\n\n"
                 "Build it with `cmd /c scripts\\build.cmd Release` and restart the app.")
        return
    if not env.cuda_available:
        st.warning(f"CUDA unavailable: {env.cuda_message or env.cuda.get('status', '')}. "
                   "CUDA variants are hidden; CPU modes work normally. There is no CPU fallback for CUDA.")
    if compact:
        cuda = env.cuda.get("name") if env.cuda_available else "unavailable"
        st.markdown(badge("engine loaded", "ok") +
                    badge(f"CUDA: {cuda}", "ok" if env.cuda_available else "warn"),
                    unsafe_allow_html=True)


def _short_gpu(name: str) -> str:
    return name.replace("NVIDIA ", "").replace("GeForce ", "")


def sidebar_brand() -> None:
    with st.sidebar:
        st.markdown('<div class="pg-brand"><div class="mark">PAGP</div><div><div class="name">PAGP</div>'
                    '<div class="tag">Parallel Computing Laboratory</div></div></div>', unsafe_allow_html=True)


def sidebar_status(env: Environment) -> None:
    """Compact system panel at the bottom of the sidebar (real probe values only)."""
    with st.sidebar:
        if not env.engine_ok:
            st.markdown('<div class="pg-sys"><div class="h">System</div><div class="r"><span>'
                        '<span class="dot bad"></span>Engine</span><b>not loaded</b></div></div>',
                        unsafe_allow_html=True)
            return
        gpu = _short_gpu(env.cuda.get("name", "GPU")) if env.cuda_available else "unavailable"
        n = len(st.session_state.get("history", []))
        rows = [
            ("ok", "Engine", f"loaded · API v{env.api_version}"),
            ("ok" if env.openmp_version else "off", "OpenMP", f"{env.openmp_max_threads} threads"
             if env.openmp_version else "not available"),
            ("ok" if env.cuda_available else "warn", "CUDA", gpu),
        ]
        if env.cuda_available:
            rows.append(("off", "VRAM", f"{env.cuda.get('total_mem_mb', 0) / 1024:.1f} GB · "
                                        f"CC {env.cuda.get('compute_capability', '?')}"))
        rows.append(("off", "Session", f"{n} experiment{'s' if n != 1 else ''}"))
        body = "".join(f'<div class="r"><span><span class="dot {d}"></span>{html.escape(k)}</span>'
                       f'<b title="{html.escape(v)}">{html.escape(v)}</b></div>' for d, k, v in rows)
        st.markdown(f'<div class="pg-sys"><div class="h">System status</div>{body}</div>', unsafe_allow_html=True)


def selector(label: str, options: list, format_func, key: str, default=None):
    """Single-choice segmented selector (a horizontal radio styled as a
    segmented control in styling.py). Returns the chosen option."""
    if not options:
        return None
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]
    index = options.index(default) if default in options else 0
    return st.radio(label, options, index=index, format_func=format_func, key=key, horizontal=True,
                    label_visibility="collapsed")


def mode_tags(modes, cuda_available: bool) -> str:
    out = []
    for m in modes:
        if m.is_cuda:
            out.append((m.title, "gpu" if cuda_available else "warn"))
        else:
            out.append((m.title, "cpu"))
    return tags(out)
