"""Session-state helpers: widgets whose values survive page and workload switches.

Streamlit forgets the state of a widget that is not rendered in a run, so
switching the workspace to another workload (or to another page) would reset
that workload's form. Each helper below keeps a shadow copy under
``_keep.<key>``: the widget is seeded from it when it reappears and the copy
is refreshed after every render. Only the user changes values; nothing here
alters a value on its own.
"""
from __future__ import annotations

from typing import Any

import streamlit as st

_PREFIX = "_keep."


def _seed(key: str, default: Any, valid=None) -> None:
    if key not in st.session_state:
        value = st.session_state.get(_PREFIX + key, default)
        if valid is not None and not valid(value):
            value = default
        st.session_state[key] = value


def _store(key: str) -> Any:
    value = st.session_state.get(key)
    st.session_state[_PREFIX + key] = value
    return value


def pills(label: str, options: list, key: str, default: list, **kw) -> list:
    opts = list(options)
    _seed(key, [d for d in default if d in opts], lambda v: isinstance(v, list) and all(x in opts for x in v))
    st.pills(label, opts, selection_mode="multi", key=key, **kw)
    return list(_store(key) or [])


def number(label: str, lo, hi, key: str, default, **kw):
    _seed(key, default, lambda v: v is not None and lo <= v <= hi)
    st.number_input(label, lo, hi, key=key, **kw)
    return _store(key)


def select(label: str, options: list, key: str, default, **kw):
    opts = list(options)
    _seed(key, default if default in opts else opts[0], lambda v: v in opts)
    st.selectbox(label, opts, key=key, **kw)
    return _store(key)


def segmented(label: str, options: list, key: str, default, **kw):
    opts = list(options)
    _seed(key, default if default in opts else opts[0], lambda v: v in opts)
    st.radio(label, opts, key=key, horizontal=True, **kw)
    return _store(key)


def text(label: str, key: str, default: str = "", **kw) -> str:
    _seed(key, default)
    st.text_input(label, key=key, **kw)
    return _store(key) or ""


def toggle(label: str, key: str, default: bool = False, **kw) -> bool:
    _seed(key, default)
    st.toggle(label, key=key, **kw)
    return bool(_store(key))
