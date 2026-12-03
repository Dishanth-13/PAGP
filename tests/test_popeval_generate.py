"""Workload 6 generators (Phase 1): determinism, value ranges, population
kinds and rejections, plus a golden check of the realistic tables against the
TierMind model parameters (transcribed independently here from
github.com/Chandan17kota/PAGP_EL tiermind/core/params.py and problem.py).

Run:  python -m pytest tests -v
"""
import math

import numpy as np
import pytest

from engine.native import (POPEVAL_EXACT_MAX_SIZE, POPEVAL_EXACT_MAX_TABLE, NativeError,
                           PopEvalProfile, PopEvalValueKind, PopulationKind, Status, load)

SEED = 20251201
EXACT = PopEvalValueKind.EXACT
REAL = PopEvalValueKind.REALISTIC


@pytest.fixture(scope="module")
def eng():
    return load()


def _same(a, b):
    return all(np.array_equal(getattr(a, f), getattr(b, f))
               for f in ("cost", "wlat", "bad", "size", "lam", "current")) and a.constants == b.constants


@pytest.mark.parametrize("kind", [REAL, EXACT])
@pytest.mark.parametrize("profile", list(PopEvalProfile))
def test_tables_deterministic(eng, kind, profile):
    a = eng.popeval_generate_tables(5003, SEED, profile, kind)
    b = eng.popeval_generate_tables(5003, SEED, profile, kind)
    c = eng.popeval_generate_tables(5003, SEED + 1, profile, kind)
    assert _same(a, b)
    assert not np.array_equal(a.cost, c.cost)
    # Prefix property: item i depends only on (seed, i) for the per-item values.
    d = eng.popeval_generate_tables(1000, SEED, profile, kind)
    assert np.array_equal(d.current, a.current[:1000])
    if kind == EXACT:
        assert np.array_equal(d.cost, a.cost[:1000]) and np.array_equal(d.size, a.size[:1000])


def test_exact_tables_ranges(eng):
    t = eng.popeval_generate_tables(200003, SEED, value_kind=EXACT)
    for arr, hi in ((t.cost, POPEVAL_EXACT_MAX_TABLE), (t.wlat, POPEVAL_EXACT_MAX_TABLE),
                    (t.size, POPEVAL_EXACT_MAX_SIZE), (t.lam, POPEVAL_EXACT_MAX_SIZE)):
        assert np.all(np.floor(arr) == arr) and arr.min() >= 1 and arr.max() <= hi
    # cost[i, k] = 1 + 3*b_i + perm_i(k): three distinct values, same b_i.
    for arr in (t.cost, t.wlat):
        base = np.sort(arr, axis=1)
        assert np.all(base[:, 1] - base[:, 0] == 1) and np.all(base[:, 2] - base[:, 1] == 1)
        assert np.all((base[:, 0] - 1) % 3 == 0)
    assert set(np.unique(t.bad)) <= {0, 1} and set(np.unique(t.current)) == {0, 1, 2}
    c = t.constants
    assert c["mu"] == 1.0 and c["sum_w"] == t.n_items
    assert c["capacity"] == [t.size.sum()] * 3 and c["iops_limit"] == [t.lam.sum()] * 3
    base_cost = t.cost[np.arange(t.n_items), t.current].sum()
    assert c["budget"] == math.ceil(1.05 * base_cost)
    assert c["mig_budget"] == math.floor(0.02 * t.size.sum())
    # The maximum is attainable in principle: 1 + 3 * (2^18 - 1) + 2.
    assert POPEVAL_EXACT_MAX_TABLE == 1 + 3 * (2 ** 18 - 1) + 2 == 786432


# ----------------------------------------------------- TierMind golden values
USD_INR = 84.0
TIERS = {   # price (INR/GB/epoch), read, write, seek, rot, bw, iops, cap_frac, hdd
    PopEvalProfile.ONPREM: [(0.14 / 30, 0.08, 0.02, 0, 0, 5000, 600000, 0.05, False),
                            (0.086 / 30, 0.15, 0.05, 0, 0, 550, 90000, 0.15, False),
                            (0.033 / 30, 0.1, 0.1, 4, 8.33, 200, 400, 1.5, True)],
    PopEvalProfile.CLOUD: [(0.125 * USD_INR / 30, 0.25, 0.3, 0, 0, 4000, 256000, 1.0, False),
                           (0.08 * USD_INR / 30, 0.7, 0.9, 0, 0, 2000, 80000, 1.0, False),
                           (0.045 * USD_INR / 30, 0.1, 0.1, 4, 8.33, 500, 500, 1.5, True)],
}
CLASSES = [  # sigma_lo, sigma_hi, read, seq, io_kb
    (0.85, 1.00, 0.70, 0.10, 16), (0.60, 0.85, 0.80, 0.30, 64), (0.40, 0.70, 0.95, 0.90, 1024),
    (0.15, 0.40, 0.10, 0.95, 256), (0.05, 0.30, 0.98, 0.95, 1024), (0.00, 0.10, 0.50, 1.00, 1024),
]


def _latency(profile):
    """TierMind latency_matrix for each class: L = read*t.read + (1-read)*t.write
    [+ (1-seq)*(seek + rot/2) on HDD] + io_kb/1024/bw*1000."""
    L = np.empty((len(CLASSES), 3))
    for c, (_, _, read, seq, io_kb) in enumerate(CLASSES):
        for k, (_, tr, tw, seek, rot, bw, _, _, hdd) in enumerate(TIERS[profile]):
            v = read * tr + (1 - read) * tw
            if hdd:
                v += (1 - seq) * (seek + rot / 2)
            L[c, k] = v + io_kb / 1024 / bw * 1000
    return L


@pytest.mark.parametrize("profile", list(PopEvalProfile))
def test_realistic_tables_follow_tiermind_model(eng, profile):
    t = eng.popeval_generate_tables(20000, SEED, profile, REAL, budget_phi=0.1, mig_frac=0.03)
    tiers = TIERS[profile]
    price = np.array([x[0] for x in tiers])
    # cost[i, k] = price_k * size_i (exactly the same product)
    assert np.array_equal(t.cost, price[None, :] * t.size[:, None])
    # wlat[i, :] = w_i * L[class_i, :]: identify each item's class by its latency ratios.
    L = _latency(profile)
    ratios = t.wlat / t.wlat[:, :1]
    cls = np.argmin(np.abs(ratios[:, None, :] - (L / L[:, :1])[None, :, :]).sum(axis=2), axis=1)
    np.testing.assert_allclose(ratios, (L / L[:, :1])[cls], rtol=1e-12)
    w = t.wlat[:, 0] / L[cls, 0]
    # bad[i, k] = sigma_i >= 0.8 and L > 1 ms; w = (1 + 3 sigma) * lam
    sigma = (w / t.lam - 1.0) / 3.0
    lo = np.array([c[0] for c in CLASSES])[cls]
    hi = np.array([c[1] for c in CLASSES])[cls]
    assert np.all(sigma >= lo - 1e-9) and np.all(sigma <= hi + 1e-9)
    expected_bad = (sigma[:, None] >= 0.8) & (L[cls] > 1.0)
    near = np.abs(sigma - 0.8) < 1e-9          # rounding-ambiguous sigma: excluded
    assert np.array_equal(t.bad[~near].astype(bool), expected_bad[~near])
    # All six classes occur with roughly their TierMind shares.
    shares = np.bincount(cls, minlength=6) / t.n_items
    np.testing.assert_allclose(shares, [0.05, 0.20, 0.15, 0.25, 0.20, 0.15], atol=0.015)
    # Request rates are normalised to the TierMind total of 1000 IOPS.
    assert math.isclose(t.lam.sum(), 1000.0, rel_tol=1e-12)
    c = t.constants
    assert c["mu"] == 0.5
    assert math.isclose(c["sum_w"], w.sum(), rel_tol=1e-12)
    for k in range(3):
        assert math.isclose(c["capacity"][k], tiers[k][7] * t.size.sum(), rel_tol=1e-12)
        assert c["iops_limit"][k] == 0.8 * tiers[k][6]
    base = t.cost[np.arange(t.n_items), t.current].sum()
    assert math.isclose(c["budget"], 1.1 * base, rel_tol=1e-12)
    assert math.isclose(c["mig_budget"], 0.03 * t.size.sum(), rel_tol=1e-12)
    assert np.all(np.isfinite(t.size)) and t.size.min() > 0


def test_generator_rejections(eng):
    bad = [dict(n_items=0), dict(n_items=2 ** 31), dict(profile=2), dict(value_kind=2),
           dict(budget_phi=-1.0), dict(budget_phi=float("nan")), dict(mig_frac=float("inf"))]
    for kw in bad:
        args = dict(n_items=10, seed=1, profile=0, value_kind=0, budget_phi=0.05, mig_frac=0.02)
        args.update(kw)
        with pytest.raises(NativeError) as exc:
            eng.popeval_generate_tables(**args)
        assert exc.value.status == Status.INVALID_ARGUMENT, kw


# ---------------------------------------------------------------- populations
def test_population_deterministic_and_kinds(eng):
    t = eng.popeval_generate_tables(3001, SEED, value_kind=EXACT)
    for kind, param in ((PopulationKind.UNIFORM, 0.0), (PopulationKind.NEAR_CURRENT, 0.3),
                        (PopulationKind.SINGLE_TIER, 0.0)):
        a = eng.popeval_generate_population(t, 17, kind, param, 5, seed=9)
        b = eng.popeval_generate_population(t, 17, kind, param, 5, seed=9)
        c = eng.popeval_generate_population(t, 17, kind, param, 5, seed=10)
        assert np.array_equal(a, b) and a.shape == (17, 3001)
        if kind != PopulationKind.SINGLE_TIER:
            assert not np.array_equal(a, c)
        invalid = a >= 3
        assert np.all(invalid.sum(axis=1) == 5)
        assert set(np.unique(a[invalid])) <= {3, 7, 255}
    single = eng.popeval_generate_population(t, 6, PopulationKind.SINGLE_TIER)
    assert np.array_equal(single, np.repeat(np.arange(6) % 3, 3001).reshape(6, 3001))
    uni = eng.popeval_generate_population(t, 64, PopulationKind.UNIFORM, seed=3)
    np.testing.assert_allclose(np.bincount(uni.ravel(), minlength=3) / uni.size, [1 / 3] * 3, atol=0.01)


def test_near_current_flips_uniformly_between_the_two_other_tiers(eng):
    t = eng.popeval_generate_tables(50000, SEED, value_kind=EXACT)
    g = eng.popeval_generate_population(t, 8, PopulationKind.NEAR_CURRENT, 0.25, seed=4)
    cur = t.current[None, :].astype(int)
    moved = g != cur
    assert abs(moved.mean() - 0.25) < 0.01
    step = (g.astype(int) - cur) % 3          # 1 or 2 for a flip
    assert set(np.unique(step[moved])) == {1, 2}
    assert abs((step[moved] == 1).mean() - 0.5) < 0.01
    assert np.all(g < 3)
    assert np.array_equal(eng.popeval_generate_population(t, 2, PopulationKind.NEAR_CURRENT, 0.0),
                          np.vstack([t.current, t.current]))
    assert np.all(eng.popeval_generate_population(t, 2, PopulationKind.NEAR_CURRENT, 1.0) != cur)


def test_population_rejections_and_empty(eng):
    t = eng.popeval_generate_tables(100, SEED, value_kind=EXACT)
    cases = [dict(population=-1), dict(population=65536), dict(kind=3),
             dict(kind=PopulationKind.NEAR_CURRENT, param=1.5),
             dict(kind=PopulationKind.NEAR_CURRENT, param=float("nan")),
             dict(kind=PopulationKind.UNIFORM, param=0.5), dict(invalid_per_candidate=101),
             dict(invalid_per_candidate=-1)]
    for kw in cases:
        args = dict(population=2, kind=PopulationKind.UNIFORM, param=0.0, invalid_per_candidate=0)
        args.update(kw)
        with pytest.raises((NativeError, ValueError)) as exc:
            eng.popeval_generate_population(t, **args)
        if isinstance(exc.value, NativeError):
            assert exc.value.status == Status.INVALID_ARGUMENT, kw
    assert eng.popeval_generate_population(t, 0).shape == (0, 100)
    full = eng.popeval_generate_population(t, 3, invalid_per_candidate=100)
    assert np.all(full >= 3)                    # every position, all distinct


def test_population_cap(eng):
    """P * N <= 2^31 - 1 is checked from n_items alone, before any gene is written."""
    import ctypes
    t = eng.popeval_generate_tables(16, SEED, value_kind=EXACT)
    view = t.view()
    view.n_items = 2 ** 30
    msg = ctypes.create_string_buffer(256)
    gen = eng._lib.pcl_popeval_generate_population
    # 1 * 2^30 is within the cap: the call proceeds to the (null) genes check.
    assert gen(ctypes.byref(view), 1, 0, 0.0, 0, 1, None, msg, 256) == Status.INVALID_ARGUMENT
    assert b"genes" in msg.value
    # 2 * 2^30 = 2^31 exceeds it.
    assert gen(ctypes.byref(view), 2, 0, 0.0, 0, 1, None, msg, 256) == Status.INVALID_ARGUMENT
    assert b"2^31-1" in msg.value
