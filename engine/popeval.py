"""Workload 6 (population fitness evaluation): independent oracle and the
aggregate comparator.

* :func:`int64_oracle` recomputes the 11 raw aggregates with exact int64
  NumPy arithmetic. It applies only to exact-integer tables
  (``PopEvalValueKind.EXACT``) and shares no code with the native reference.
* :func:`compare_aggregates` is the validation rule of the frozen
  specification (docs/workload6_spec.md):

  - ``exact=True``: every aggregate must be bit-identical (compared as
    64-bit patterns, so even -0.0 vs 0.0 differs);
  - ``exact=False``: CRIT and INVALID must be equal; each floating
    aggregate must satisfy ``|got - ref| <= reduction_error_bound(N, |ref|)``
    (all terms are non-negative, so sum|terms| == ref). Non-finite values
    always fail.

The guarantees apply to the 11 raw aggregates only, not to the derived F/G.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

AGGREGATES = ("STORAGE", "WLAT", "MOVED", "GB0", "GB1", "GB2", "IOPS0", "IOPS1", "IOPS2",
              "CRIT", "INVALID")
A_STORAGE, A_WLAT, A_MOVED = 0, 1, 2
A_GB0, A_IOPS0 = 3, 6
A_CRIT, A_INVALID = 9, 10
N_AGG = 11
FLOAT_AGGREGATES = tuple(range(0, 9))
COUNT_AGGREGATES = (A_CRIT, A_INVALID)

_U = 2.0 ** -53


def reduction_error_bound(n: int, sum_abs):
    """Python copy of pcl::reduction_error_bound (core/common/validation.cpp):
    (gamma_{n-1} + 2u + n u^2) * sum_abs, gamma_m = m u / (1 - m u)."""
    if n <= 1:
        return np.zeros_like(np.asarray(sum_abs, dtype=np.float64))
    mu = (n - 1.0) * _U
    gamma = mu / (1.0 - mu)
    return (gamma + 2.0 * _U + n * _U * _U) * np.asarray(sum_abs, dtype=np.float64)


def int64_oracle(cost, wlat, bad, size, lam, current, genes) -> np.ndarray:
    """Exact aggregates (P, 11) as int64 for integer-valued tables."""
    cost = np.asarray(cost)
    wlat = np.asarray(wlat)
    size = np.asarray(size)
    lam = np.asarray(lam)
    for name, arr in (("cost", cost), ("wlat", wlat), ("size", size), ("lam", lam)):
        if not np.all(np.floor(arr) == arr) or np.any(arr < 0) or np.any(arr > 2.0 ** 53):
            raise ValueError(f"int64_oracle needs integer-valued tables; {name} is not")
    ci = cost.astype(np.int64)
    wi = wlat.astype(np.int64)
    si = size.astype(np.int64)
    li = lam.astype(np.int64)
    bi = np.asarray(bad).astype(np.int64)
    cur = np.asarray(current).astype(np.int64)
    X = np.asarray(genes).astype(np.int64)
    P, n = X.shape
    valid = X < 3
    Xc = np.where(valid, X, 0)
    rows = np.arange(n)[None, :]
    out = np.zeros((P, N_AGG), dtype=np.int64)
    out[:, A_STORAGE] = np.where(valid, ci[rows, Xc], 0).sum(axis=1)
    out[:, A_WLAT] = np.where(valid, wi[rows, Xc], 0).sum(axis=1)
    out[:, A_MOVED] = np.where(valid & (Xc != cur[None, :]), si[None, :], 0).sum(axis=1)
    for k in range(3):
        on = valid & (Xc == k)
        out[:, A_GB0 + k] = np.where(on, si[None, :], 0).sum(axis=1)
        out[:, A_IOPS0 + k] = np.where(on, li[None, :], 0).sum(axis=1)
    out[:, A_CRIT] = np.where(valid, bi[rows, Xc], 0).sum(axis=1)
    out[:, A_INVALID] = (~valid).sum(axis=1)
    return out


def oracle_for(tables, genes) -> np.ndarray:
    """int64_oracle for an engine.native.PopEvalTables."""
    return int64_oracle(tables.cost, tables.wlat, tables.bad, tables.size, tables.lam,
                        tables.current, genes)


@dataclass
class AggregateComparison:
    valid: bool
    exact: bool
    mismatches: int
    first_bad: Optional[tuple]            # (candidate, aggregate index) or None
    bad_aggregates: tuple                 # aggregate indices with at least one mismatch
    max_error_ratio: float                # max |got-ref| / bound over float aggregates (bound mode)

    @property
    def first_bad_name(self) -> Optional[str]:
        return None if self.first_bad is None else AGGREGATES[self.first_bad[1]]


def compare_aggregates(got, ref, n_items: int, exact: bool) -> AggregateComparison:
    """Validation rule of the frozen specification (see module docstring)."""
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if got.shape != ref.shape or got.ndim != 2 or got.shape[1] != N_AGG:
        raise ValueError(f"aggregates must both have shape (P, 11), got {got.shape} and {ref.shape}")
    if exact:
        bad = np.ascontiguousarray(got).view(np.uint64) != np.ascontiguousarray(ref).view(np.uint64)
        ratio = 0.0
    else:
        finite = np.isfinite(got) & np.isfinite(ref)
        bad = ~finite
        cnt = list(COUNT_AGGREGATES)
        bad[:, cnt] |= got[:, cnt] != ref[:, cnt]
        flt = list(FLOAT_AGGREGATES)
        diff = np.abs(got[:, flt] - ref[:, flt])
        bound = reduction_error_bound(int(n_items), np.abs(ref[:, flt]))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(bound > 0, diff / bound, np.where(diff > 0, np.inf, 0.0))
        r = np.where(finite[:, flt], r, np.inf)
        bad[:, flt] |= diff > bound
        ratio = float(r.max()) if r.size else 0.0
    idx = np.argwhere(bad)
    first = (int(idx[0, 0]), int(idx[0, 1])) if idx.size else None
    cols = tuple(int(c) for c in np.flatnonzero(bad.any(axis=0)))
    return AggregateComparison(valid=not idx.size, exact=bool(exact), mismatches=int(idx.shape[0]),
                               first_bad=first, bad_aggregates=cols, max_error_ratio=ratio)


# ------------------------------------------------------------ workload metadata
# Engine-side description of Workload 6 (JSON-serialisable, for the runner
# CLI, the experiment driver and any front end). Defaults are the native
# mode defaults (spec field 0); nothing here changes behaviour.
WORKLOAD = {
    "id": "popeval",
    "name": "Population fitness evaluation",
    "description": ("Evaluates P candidate tier placements of N data items (TierMind model): "
                    "11 raw aggregates per candidate (cost, weighted latency, moved bytes, "
                    "per-tier GB and IOPS, critical and invalid counts)."),
    "spec": "docs/workload6_spec.md",
    "modes": [
        {"id": 0, "label": "sequential", "cuda": False,
         "description": "per-candidate loop, the speedup baseline"},
        {"id": 1, "label": "openmp", "cuda": False,
         "description": "population-parallel (bit-identical to mode 0) or item-parallel"},
        {"id": 2, "label": "cuda_basic", "cuda": True,
         "description": "S0: int32 genes, AoS tables re-uploaded per run, tree reduction, two-stage"},
        {"id": 3, "label": "cuda_optimized", "cuda": True,
         "description": ("candidate tiling, SoA, uint8 genes, resident tables, warp shuffles, "
                         "optional FP64 atomics")},
    ],
    "inputs": {
        "n_items": {"min": 1, "max": 2**31 - 1, "default": 100_000},
        "population": {"min": 0, "max": 65535, "default": 64,
                       "note": "P * N <= 2^31 - 1"},
        "table_kind": {"choices": ["realistic", "exact"], "default": "realistic",
                       "note": "exact = integer tables, bit-exact validation (N <= 786432)"},
        "population_kind": {"choices": ["uniform", "near_current", "single_tier"],
                            "default": "uniform"},
        "seed": {"default": 20251201, "note": "tables use seed, the population seed + 1"},
    },
    "options": {
        "openmp": {
            "threads": {"default": 0, "note": "0 = OpenMP default"},
            "omp_strategy": {"choices": {1: "population", 2: "item"}, "default": 1},
            "omp_schedule": {"choices": {1: "static", 2: "dynamic"}, "default": 1},
        },
        "cuda_basic": {
            "cuda_block_size": {"choices": [32, 64, 128, 256, 512, 1024], "default": 256},
            "grid_items": {"default": 0, "note": "0 = min(ceil(N / block), 4 * SMs)"},
        },
        "cuda_optimized": {
            "cuda_block_size": {"choices": [32, 64, 128, 256, 512, 1024], "default": 256,
                                "note": "a block above the kernel's register limit is rejected"},
            "grid_items": {"default": 0, "note": "0 = min(ceil(N / block), 4 * SMs)"},
            "cand_tile": {"choices": [1, 2, 4, 8], "default": 2},
            "layout": {"choices": {1: "aos", 2: "soa"}, "default": 2},
            "gene_bytes": {"choices": [1, 4], "default": 1},
            "tables": {"choices": {1: "resident", 2: "re-uploaded"}, "default": 1},
            "block_reduce": {"choices": {1: "tree", 2: "warp shuffle"}, "default": 2},
            "final_reduce": {"choices": {1: "two-stage", 2: "fp64 atomics"}, "default": 1},
        },
    },
    "metrics": ["compute_median_ms", "h2d_ms", "d2h_ms", "end_to_end_ms", "speedup",
                "kernel_speedup", "efficiency", "throughput_mitems", "transfer_overhead",
                "table_upload_ms", "regs_per_thread", "local_bytes", "max_error_ratio",
                "host_bytes", "device_bytes", "valid"],
    "experiments": ["smoke", "full", "E1", "E2", "E3a", "E3b", "E3c", "E4"],
}

OMP_FIELDS = ("omp_strategy", "omp_schedule")
CUDA_BASIC_FIELDS = ("cuda_block_size", "grid_items")
CUDA_OPT_FIELDS = ("cuda_block_size", "grid_items", "cand_tile", "layout", "gene_bytes", "tables",
                   "block_reduce", "final_reduce")


def mode_spec_fields(mode: int, options: dict) -> dict:
    """The spec fields that apply to ``mode``, taken from ``options`` (0 /
    absent = mode default). Options of other modes are not passed on, so a
    CUDA switch never changes a CPU run and vice versa."""
    allowed = {0: (), 1: OMP_FIELDS, 2: CUDA_BASIC_FIELDS, 3: CUDA_OPT_FIELDS}[int(mode)]
    return {k: int(v) for k, v in options.items() if k in allowed and v}
