"""Reusable Streamlit components."""
from __future__ import annotations

import html
from typing import Optional

import streamlit as st

from .analysis import Observation
from .engine_state import Environment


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


def metric_card(label: str, value: str, sub: str = "", accent: str = "blue") -> None:
    st.markdown(
        f"""<div class="pcl-card accent-{accent}"><div class="lbl">{html.escape(label)}</div>
        <div class="val">{html.escape(value)}</div><div class="sub">{html.escape(sub)}</div></div>""",
        unsafe_allow_html=True,
    )


def badge(text: str, kind: str = "info") -> str:
    return f'<span class="pcl-badge {kind}">{html.escape(text)}</span>'


def chips(items: list[str]) -> str:
    return "".join(f'<span class="pcl-chip">{html.escape(str(i))}</span>' for i in items)


def observation(obs: Observation) -> None:
    st.markdown(
        f"""<div class="pcl-obs {obs.kind}"><div class="topic">{html.escape(obs.topic)}</div>
        {html.escape(obs.text)}</div>""",
        unsafe_allow_html=True,
    )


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


def sidebar_status(env: Environment) -> None:
    with st.sidebar:
        st.markdown("---")
        if not env.engine_ok:
            st.markdown(badge("engine not loaded", "bad"), unsafe_allow_html=True)
            return
        st.markdown(badge(f"API v{env.api_version}", "info") +
                    badge(f"{env.openmp_max_threads} threads", "info"), unsafe_allow_html=True)
        if env.cuda_available:
            st.markdown(badge(env.cuda.get("name", "GPU"), "ok"), unsafe_allow_html=True)
        else:
            st.markdown(badge("CUDA unavailable", "warn"), unsafe_allow_html=True)
        n = len(st.session_state.get("history", []))
        st.caption(f"{n} experiment{'s' if n != 1 else ''} in this session")


def selector(label: str, options: list, format_func, key: str, default=None):
    """Single-choice segmented selector (a horizontal radio styled as a
    segmented control in styling.py). Returns the chosen option."""
    if not options:
        return None
    index = options.index(default) if default in options else 0
    return st.radio(label, options, index=index, format_func=format_func, key=key, horizontal=True,
                    label_visibility="collapsed")


def empty_state(text: str, link_page: Optional[str] = None, link_label: str = "") -> None:
    st.info(text)
    if link_page:
        st.page_link(link_page, label=link_label, icon=":material/arrow_forward:")
