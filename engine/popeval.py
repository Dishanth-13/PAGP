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
