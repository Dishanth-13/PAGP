"""Workload 6 reference, comparator and derive (Phase 1).

* Exact-integer tables: the native compensated reference must equal an
  independent int64 NumPy oracle bit for bit.
* Comparator mutation tests: expectations built from inputs with one item
  omitted, one gene moved to another tier, or one aggregate changed by +1 must
  be rejected (bit-exact rule), and the affected aggregate columns reported.
* Realistic tables: the reference agrees with float64 NumPy sums within the
  any-order error bound; the bound itself is neither weakened nor too tight.
* Derive: the native F/G equal TierMind's derive() formulas, transcribed
  independently here from tiermind/core/objectives.py.

Run:  python -m pytest tests -v
"""
import numpy as np
import pytest

from engine import popeval as pe
from engine.native import NativeError, PopEvalValueKind, PopulationKind, Status, load

SEED = 20251201
EXACT = PopEvalValueKind.EXACT


@pytest.fixture(scope="module")
def eng():
    return load()


# ------------------------------------------------------------ exact oracle
@pytest.mark.parametrize("n,P", [(1, 1), (31, 3), (33, 7), (257, 5), (4099, 9), (100003, 3)])
def test_reference_equals_int64_oracle(eng, n, P):
    t = eng.popeval_generate_tables(n, SEED, value_kind=EXACT)
    for kind, param in ((PopulationKind.UNIFORM, 0.0), (PopulationKind.NEAR_CURRENT, 0.2),
                        (PopulationKind.SINGLE_TIER, 0.0)):
        g = eng.popeval_generate_population(t, P, kind, param, min(2, n - 1), seed=7)
        ref = eng.popeval_reference(t, g)
        oracle = pe.oracle_for(t, g)
        assert np.array_equal(ref, oracle.astype(np.float64))
        assert pe.compare_aggregates(ref, oracle.astype(np.float64), n, exact=True).valid


def test_reference_edge_populations(eng):
    t = eng.popeval_generate_tables(500, SEED, value_kind=EXACT)
    allbad = np.full((2, 500), 255, dtype=np.uint8)
    ref = eng.popeval_reference(t, allbad)
    assert np.all(ref[:, :10] == 0) and np.all(ref[:, 10] == 500)
    for k in range(3):
        one = np.full((1, 500), k, dtype=np.uint8)
        r = eng.popeval_reference(t, one)[0]
        assert r[pe.A_GB0 + k] == t.size.sum() and r[pe.A_IOPS0 + k] == t.lam.sum()
        assert r[pe.A_MOVED] == t.size[t.current != k].sum()
    assert eng.popeval_reference(t, np.empty((0, 500), dtype=np.uint8)).shape == (0, 11)


def test_reference_rejects_invalid_tables(eng):
    t = eng.popeval_generate_tables(64, SEED, value_kind=EXACT)
    g = np.zeros((1, 64), dtype=np.uint8)
    for name, idx, value in (("cost", (3, 1), np.nan), ("wlat", (0, 0), -1.0),
                             ("size", 5, np.inf), ("lam", 9, -0.5), ("bad", (2, 2), 2),
                             ("current", 7, 3)):
        arr = getattr(t, name)
        old = arr[idx]
        arr[idx] = value
        with pytest.raises(NativeError) as exc:
            eng.popeval_reference(t, g)
        assert exc.value.status == Status.INVALID_ARGUMENT and name in str(exc.value)
        arr[idx] = old
    eng.popeval_reference(t, g)   # restored tables are valid again


# ----------------------------------------------------- comparator mutations
def _positions(n, rng):
    return sorted({0, 1, 31, 32, 255, 256, n - 1, int(rng.integers(0, n))})


@pytest.mark.parametrize("n", [257, 4099])
def test_mutation_omitted_item_is_detected(eng, n):
    t = eng.popeval_generate_tables(n, SEED, value_kind=EXACT)
    g = eng.popeval_generate_population(t, 4, PopulationKind.UNIFORM, 0.0, 2, seed=11)
    correct = eng.popeval_reference(t, g)
    rng = np.random.default_rng(1)
    for j in _positions(n, rng):
        keep = np.arange(n) != j
        mutated = pe.int64_oracle(t.cost[keep], t.wlat[keep], t.bad[keep], t.size[keep],
                                  t.lam[keep], t.current[keep], g[:, keep]).astype(np.float64)
        rep = pe.compare_aggregates(correct, mutated, n, exact=True)
        assert not rep.valid, f"omitting item {j} went undetected"
        for p in range(g.shape[0]):
            x = int(g[p, j])
            row = pe.compare_aggregates(correct[p:p + 1], mutated[p:p + 1], n, exact=True)
            expected = {pe.A_INVALID} if x >= 3 else {pe.A_STORAGE, pe.A_WLAT, pe.A_GB0 + x,
                                                       pe.A_IOPS0 + x}
            assert expected <= set(row.bad_aggregates), (j, p, x, row.bad_aggregates)


@pytest.mark.parametrize("n", [257, 4099])
def test_mutation_wrong_tier_is_detected(eng, n):
    t = eng.popeval_generate_tables(n, SEED, value_kind=EXACT)
    g = eng.popeval_generate_population(t, 3, PopulationKind.UNIFORM, 0.0, 0, seed=12)
    correct = eng.popeval_reference(t, g)
    rng = np.random.default_rng(2)
    for j in _positions(n, rng):
        for p in range(g.shape[0]):
            k = int(g[p, j])
            for k2 in {0, 1, 2} - {k}:
                h = g.copy()
                h[p, j] = k2
                mutated = pe.oracle_for(t, h).astype(np.float64)
                row = pe.compare_aggregates(correct[p:p + 1], mutated[p:p + 1], n, exact=True)
                assert not row.valid, f"tier {k}->{k2} of item {j} went undetected"
                # Distinct per-tier values: STORAGE and WLAT always change; GB/IOPS move.
                assert {pe.A_STORAGE, pe.A_WLAT, pe.A_GB0 + k, pe.A_GB0 + k2,
                        pe.A_IOPS0 + k, pe.A_IOPS0 + k2} <= set(row.bad_aggregates)
                others = [q for q in range(g.shape[0]) if q != p]
                assert pe.compare_aggregates(correct[others], mutated[others], n, exact=True).valid


def test_mutation_plus_one_in_any_aggregate_is_detected(eng):
    t = eng.popeval_generate_tables(1000, SEED, value_kind=EXACT)
    g = eng.popeval_generate_population(t, 3, PopulationKind.UNIFORM, 0.0, 1, seed=13)
    ref = eng.popeval_reference(t, g)
    for p in range(3):
        for a in range(11):
            bad = ref.copy()
            bad[p, a] += 1.0
            rep = pe.compare_aggregates(bad, ref, 1000, exact=True)
            assert not rep.valid and rep.first_bad == (p, a) and rep.bad_aggregates == (a,)
            # The tolerance rule catches it as well: +1 is far above the bound.
            assert not pe.compare_aggregates(bad, ref, 1000, exact=False).valid
    neg = ref.copy()
    neg[0, pe.A_MOVED] = -0.0 if ref[0, pe.A_MOVED] == 0 else ref[0, pe.A_MOVED]
    if ref[0, pe.A_MOVED] == 0:
        assert not pe.compare_aggregates(neg, ref, 1000, exact=True).valid   # bit patterns differ


# ------------------------------------------------------- realistic tables
@pytest.mark.parametrize("n", [1, 33, 4099, 200003])
def test_realistic_reference_within_bound(eng, n):
    t = eng.popeval_generate_tables(n, SEED, value_kind=PopEvalValueKind.REALISTIC)
    g = eng.popeval_generate_population(t, 5, PopulationKind.UNIFORM, 0.0, min(3, n), seed=5)
    ref = eng.popeval_reference(t, g)
    # Independent float64 evaluation with NumPy's pairwise summation (a
    # different order): must agree within the any-order bound.
    valid = g < 3
    Xc = np.where(valid, g, 0).astype(np.intp)
    rows = np.arange(n)[None, :]
    other = np.zeros_like(ref)
    other[:, 0] = np.where(valid, t.cost[rows, Xc], 0.0).sum(axis=1)
    other[:, 1] = np.where(valid, t.wlat[rows, Xc], 0.0).sum(axis=1)
    other[:, 2] = np.where(valid & (Xc != t.current[None, :]), t.size[None, :], 0.0).sum(axis=1)
    for k in range(3):
        on = valid & (Xc == k)
        other[:, 3 + k] = np.where(on, t.size[None, :], 0.0).sum(axis=1)
        other[:, 6 + k] = np.where(on, t.lam[None, :], 0.0).sum(axis=1)
    other[:, 9] = np.where(valid, t.bad[rows, Xc], 0).sum(axis=1)
    other[:, 10] = (~valid).sum(axis=1)
    rep = pe.compare_aggregates(other, ref, n, exact=False)
    assert rep.valid and rep.max_error_ratio <= 1.0, rep


def test_bound_rule_is_neither_weakened_nor_too_tight(eng):
    n = 4099
    t = eng.popeval_generate_tables(n, SEED, value_kind=PopEvalValueKind.REALISTIC)
    g = eng.popeval_generate_population(t, 2, seed=6)
    ref = eng.popeval_reference(t, g)
    bound = pe.reduction_error_bound(n, np.abs(ref[:, :9]))
    inside = ref.copy()
    inside[:, :9] += 0.5 * bound
    rep = pe.compare_aggregates(inside, ref, n, exact=False)
    # The bound is only a few ulps wide, so ref + 0.5*bound rounds to a whole
    # ulp: the measured ratio is close to, not exactly, 0.5.
    assert rep.valid and 0.4 < rep.max_error_ratio < 0.6
    outside = ref.copy()
    outside[0, pe.A_WLAT] += 2.0 * bound[0, pe.A_WLAT]
    rep = pe.compare_aggregates(outside, ref, n, exact=False)
    assert not rep.valid and rep.first_bad == (0, pe.A_WLAT) and rep.max_error_ratio > 1.5
    nan = ref.copy()
    nan[1, pe.A_MOVED] = np.nan
    assert not pe.compare_aggregates(nan, ref, n, exact=False).valid
    crit = ref.copy()
    crit[0, pe.A_CRIT] += 1
    assert pe.compare_aggregates(crit, ref, n, exact=False).bad_aggregates == (pe.A_CRIT,)
    # Same formula as the native helper (validation.cpp).
    u = 2.0 ** -53
    assert pe.reduction_error_bound(n, 1.0) == ((n - 1) * u / (1 - (n - 1) * u) + 2 * u + n * u * u)
    assert float(pe.reduction_error_bound(1, 5.0)) == 0.0


def test_int64_oracle_refuses_non_integer_tables(eng):
    t = eng.popeval_generate_tables(10, SEED, value_kind=PopEvalValueKind.REALISTIC)
    with pytest.raises(ValueError):
        pe.oracle_for(t, np.zeros((1, 10), dtype=np.uint8))


# ------------------------------------------------------------------ derive
def tiermind_derive(c, agg):
    """Transcription of tiermind/core/objectives.py derive() with the
    constants passed explicitly (W = sum_w, iops_limit = 0.8 * P_k)."""
    agg = np.atleast_2d(agg)
    F = np.column_stack([agg[:, 0] + c["mu"] * agg[:, 2], agg[:, 1] / c["sum_w"], agg[:, 2]])
    G = np.empty((agg.shape[0], 10))
    G[:, 0] = (agg[:, 0] - c["budget"]) / c["budget"] if np.isfinite(c["budget"]) else -1.0
    for k in range(3):
        G[:, 1 + k] = (agg[:, 3 + k] - c["capacity"][k]) / max(c["capacity"][k], 1e-12)
        G[:, 4 + k] = (agg[:, 6 + k] - c["iops_limit"][k]) / max(c["iops_limit"][k], 1e-12)
    G[:, 7] = agg[:, 9]
    G[:, 8] = ((agg[:, 2] - c["mig_budget"]) / max(c["mig_budget"], 1e-9)
               if np.isfinite(c["mig_budget"]) else -1.0)
    G[:, 9] = agg[:, 10]
    return F, G


@pytest.mark.parametrize("kind", [PopEvalValueKind.REALISTIC, EXACT])
def test_derive_matches_tiermind_formulas(eng, kind):
    t = eng.popeval_generate_tables(5000, SEED, value_kind=kind)
    g = eng.popeval_generate_population(t, 40, PopulationKind.NEAR_CURRENT, 0.3, 1, seed=8)
    agg = eng.popeval_reference(t, g)
    F, G = eng.popeval_derive(t.constants, agg)
    eF, eG = tiermind_derive(t.constants, agg)
    np.testing.assert_allclose(F, eF, rtol=1e-15, atol=0)
    np.testing.assert_allclose(G, eG, rtol=1e-15, atol=1e-300)
    inf = dict(t.constants, budget=float("inf"), mig_budget=float("inf"))
    F2, G2 = eng.popeval_derive(inf, agg)
    assert np.all(G2[:, 0] == -1.0) and np.all(G2[:, 8] == -1.0)
    z = dict(t.constants, mig_budget=0.0)            # M = 0 is allowed: max(M, 1e-9)
    _, G3 = eng.popeval_derive(z, agg)
    np.testing.assert_allclose(G3[:, 8], agg[:, 2] / 1e-9, rtol=1e-15)


def test_derive_hand_computed():
    from engine.native import load as _load
    e = _load()
    c = {"budget": 100.0, "mig_budget": 10.0, "mu": 0.5, "sum_w": 4.0,
         "capacity": [5.0, 10.0, 20.0], "iops_limit": [8.0, 16.0, 32.0]}
    agg = np.array([[120, 8, 4, 6, 10, 10, 4, 16, 64, 2, 1]], dtype=np.float64)
    F, G = e.popeval_derive(c, agg)
    assert F.tolist() == [[122.0, 2.0, 4.0]]
    np.testing.assert_allclose(G[0], [0.2, 0.2, 0.0, -0.5, -0.5, 0.0, 1.0, 2.0, -0.6, 1.0], rtol=1e-15)


@pytest.mark.parametrize("key,value", [("budget", 0.0), ("budget", -1.0), ("budget", float("nan")),
                                       ("budget", float("-inf")), ("mig_budget", -1e-9),
                                       ("mig_budget", float("nan")), ("mu", -0.5),
                                       ("mu", float("inf")), ("sum_w", 0.0), ("sum_w", float("inf"))])
def test_derive_rejects_invalid_constants(eng, key, value):
    c = {"budget": 100.0, "mig_budget": 10.0, "mu": 0.5, "sum_w": 4.0,
         "capacity": [5.0, 10.0, 20.0], "iops_limit": [8.0, 16.0, 32.0]}
    c[key] = value
    with pytest.raises(NativeError) as exc:
        eng.popeval_derive(c, np.zeros((1, 11)))
    assert exc.value.status == Status.INVALID_ARGUMENT


@pytest.mark.parametrize("key,k,value", [("capacity", 0, 0.0), ("capacity", 2, float("nan")),
                                         ("iops_limit", 1, -1.0), ("iops_limit", 0, float("inf"))])
def test_derive_rejects_invalid_tier_constants(eng, key, k, value):
    c = {"budget": 100.0, "mig_budget": 10.0, "mu": 0.5, "sum_w": 4.0,
         "capacity": [5.0, 10.0, 20.0], "iops_limit": [8.0, 16.0, 32.0]}
    c[key][k] = value
    with pytest.raises(NativeError):
        eng.popeval_derive(c, np.zeros((1, 11)))
