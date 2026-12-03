"""Native engine access for the Streamlit app.

The engine (DLL) and the CUDA probe are cached per server process; benchmark
results are NEVER cached. A process-wide lock serialises experiments so two
browser sessions cannot run GPU benchmarks concurrently and distort each
other's timings.
"""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from typing import Optional

import streamlit as st

from engine.native import NativeEngine, load


@dataclass
class Environment:
    engine_ok: bool
    engine_error: Optional[str] = None
    dll_path: str = ""
    api_version: Optional[int] = None
    openmp_version: Optional[int] = None
    openmp_max_threads: Optional[int] = None
    cuda_available: bool = False
    cuda_message: str = ""
    cuda: dict = field(default_factory=dict)
    build: dict = field(default_factory=dict)      # PclBuildInfo (compiler, CUDA arch, flags)

    @property
    def cuda_versions(self) -> str:
        rt, drv = self.cuda.get("runtime_version") or 0, self.cuda.get("driver_version") or 0
        if not rt and not drv:
            return "—"
        return f"runtime {rt // 1000}.{(rt % 1000) // 10} · driver {drv // 1000}.{(drv % 1000) // 10}"

    @property
    def openmp_label(self) -> str:
        known = {200203: "2.0", 200505: "2.5", 200805: "3.0", 201107: "3.1", 201307: "4.0",
                 201511: "4.5", 201811: "5.0", 202011: "5.1"}
        if not self.openmp_version:
            return "not available"
        return f"OpenMP {known.get(self.openmp_version, '?')} (_OPENMP={self.openmp_version})"


@st.cache_resource(show_spinner="Loading native engine…")
def _engine() -> tuple[Optional[NativeEngine], Optional[str]]:
    try:
        return load(), None
    except Exception as exc:   # shown on every page, never hidden
        return None, f"{type(exc).__name__}: {exc}"


@st.cache_resource(show_spinner="Probing CUDA device…")
def _environment() -> Environment:
    eng, err = _engine()
    if eng is None:
        return Environment(engine_ok=False, engine_error=err)
    probe = eng.cuda_probe()   # runs a tiny verification kernel, not a benchmark
    cuda = {k: v for k, v in asdict(probe).items() if k not in ("extra",)}
    cuda["status"] = probe.status.name
    return Environment(
        engine_ok=True, dll_path=str(eng.path), api_version=eng.api_version(),
        openmp_version=eng.openmp_version(), openmp_max_threads=eng.openmp_max_threads(),
        cuda_available=probe.available, cuda_message=probe.message, cuda=cuda, build=eng.build_info(),
    )


def engine() -> Optional[NativeEngine]:
    return _engine()[0]


def environment() -> Environment:
    return _environment()


def refresh_environment() -> None:
    """Re-probe CUDA (e.g. after plugging in AC power or changing GPU mode)."""
    _environment.clear()


@st.cache_resource
def run_lock() -> threading.Lock:
    return threading.Lock()


def history() -> list[dict]:
    if "history" not in st.session_state:
        st.session_state["history"] = []
    return st.session_state["history"]


def set_history(items: list[dict]) -> None:
    st.session_state["history"] = items
