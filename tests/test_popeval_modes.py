"""Workload 6 execution modes: correctness of every implemented mode against
the int64 NumPy oracle (exact-integer tables, bit-exact) and the compensated
reference (realistic tables, error bound), plus the benchmark protocol.

Run:  python -m pytest tests -v
"""
import itertools

import numpy as np
import pytest

from engine import popeval as pe
from engine.native import (NativeError, PopEvalMode, PopEvalValueKind, PopulationKind, Status,
                           load, popeval_spec)

# Execution modes implemented so far.
IMPLEMENTED = set(PopEvalMode)

SIZES = [1, 31, 33, 257, 4099, 100003]
SEEDS = [7, 20251201]


@pytest.fixture(scope="module")
def eng():
    return load()


@pytest.fixture(scope="module")
def cuda_available(eng):
    return eng.cuda_probe().available


def need(mode, cuda_available):
    if mode not in IMPLEMENTED:
        pytest.skip(f"{mode.name} is not implemented yet")
    if mode.is_cuda and not cuda_available:
        pytest.skip("CUDA not available")


def populations(eng, t, seed):
    """Uneven population mixing every population kind, invalid genes and an
    all-invalid candidate."""
    n = t.n_items
    parts = [eng.popeval_generate_population(t, 5, kind=PopulationKind.UNIFORM, seed=seed,
                                             invalid_per_candidate=min(n, 3)),
             eng.popeval_generate_population(t, 3, kind=PopulationKind.SINGLE_TIER, seed=seed),
             eng.popeval_generate_population(t, 4, kind=PopulationKind.NEAR_CURRENT, param=0.3,
                                             seed=seed + 1)]
    allbad = np.full((1, n), 7, dtype=np.uint8)
    allbad[0, ::2] = 255
    return np.ascontiguousarray(np.vstack(parts + [allbad]))       # P = 13


# Execution configurations per mode (spec fields; 0 = mode default).
def configs(mode):
    if mode == PopEvalMode.SEQUENTIAL:
        return [dict()]
    if mode == PopEvalMode.OPENMP:
        return [dict(omp_strategy=s, omp_schedule=c, threads=th)
                for s, c, th in itertools.product((1, 2), (1, 2), (1, 3, 16))]
    if mode == PopEvalMode.CUDA_BASIC:
        return [dict(cuda_block_size=b, grid_items=gi)
                for b, gi in itertools.product((32, 96, 160, 256, 1024), (0, 1, 7))]
    return [dict(cand_tile=T, layout=L, gene_bytes=G, block_reduce=B, final_reduce=F, tables=R)
            for T, L, G, B, F, R in itertools.product((1, 2, 4, 8), (1, 2), (1, 4), (1, 2), (1, 2),
                                                      (1, 2))]


def run(eng, mode, t, g, cfg, exact=False):
    cfg = dict(cfg)
    threads = cfg.pop("threads", 0)
    spec = popeval_spec(g.shape[0], exact_validation=1 if exact else 0, **cfg)
    return eng.popeval_compute(mode, t, g, spec, threads=threads)


# ------------------------------------------------------------ exact tables
@pytest.mark.parametrize("mode", list(PopEvalMode))
@pytest.mark.parametrize("n", SIZES)
def test_exact_bit_identical(eng, cuda_available, mode, n):
    need(mode, cuda_available)
    cfgs = configs(mode)
    if mode == PopEvalMode.CUDA_OPTIMIZED and n not in (33, 4099):
        cfgs = cfgs[::9]                       # full matrix at two sizes, a spread elsewhere
    for seed in SEEDS:
        t = eng.popeval_generate_tables(n, seed, value_kind=PopEvalValueKind.EXACT)
        g = populations(eng, t, seed)
        oracle = pe.oracle_for(t, g).astype(np.float64)
        for cfg in cfgs:
            got = run(eng, mode, t, g, cfg, exact=True)
            c = pe.compare_aggregates(got, oracle, n, exact=True)
            assert c.valid, (mode.name, n, seed, cfg, c)


@pytest.mark.parametrize("mode", [PopEvalMode.CUDA_BASIC, PopEvalMode.CUDA_OPTIMIZED])
def test_cuda_block_sizes_exact(eng, cuda_available, mode):
    need(mode, cuda_available)
    t = eng.popeval_generate_tables(4099, 3, value_kind=PopEvalValueKind.EXACT)
    g = populations(eng, t, 3)
    oracle = pe.oracle_for(t, g).astype(np.float64)
    extra = [dict()] if mode == PopEvalMode.CUDA_BASIC else \
        [dict(block_reduce=1), dict(block_reduce=2, cand_tile=8), dict(final_reduce=2)]
    for e in extra:
        rejected = []
        for b in range(32, 1025, 32):
            try:
                got = run(eng, mode, t, g, dict(cuda_block_size=b, **e), exact=True)
            except NativeError as exc:
                # A kernel whose registers do not allow b threads per block is
                # rejected with a diagnostic; the block size is never changed.
                assert exc.status == Status.INVALID_ARGUMENT and "exceeds" in str(exc), (b, e, exc)
                rejected.append(b)
                continue
            assert pe.compare_aggregates(got, oracle, 4099, exact=True).valid, (b, e)
        # Rejections only above a limit, and never at or below the default block (256).
        assert rejected == list(range(rejected[0], 1025, 32)) if rejected else True, (e, rejected)
        assert not rejected or rejected[0] > 256, (e, rejected)
        if mode == PopEvalMode.CUDA_BASIC:
            assert not rejected


# -------------------------------------------------------- realistic tables
@pytest.mark.parametrize("mode", list(PopEvalMode))
@pytest.mark.parametrize("profile", [0, 1])
def test_realistic_within_bound(eng, cuda_available, mode, profile):
    need(mode, cuda_available)
    n = 100003
    t = eng.popeval_generate_tables(n, 11, profile=profile, value_kind=PopEvalValueKind.REALISTIC)
    g = populations(eng, t, 11)
    ref = eng.popeval_reference(t, g)
    cfgs = configs(mode) if mode != PopEvalMode.CUDA_OPTIMIZED else configs(mode)[::5]
    for cfg in cfgs:
        got = run(eng, mode, t, g, cfg)
        c = pe.compare_aggregates(got, ref, n, exact=False)
        assert c.valid and c.max_error_ratio <= 1.0, (mode.name, cfg, c)
        assert np.array_equal(got[:, [pe.A_CRIT, pe.A_INVALID]], ref[:, [pe.A_CRIT, pe.A_INVALID]])


@pytest.mark.parametrize("mode", list(PopEvalMode))
def test_benchmark_validates_realistic(eng, cuda_available, mode):
    need(mode, cuda_available)
    t = eng.popeval_generate_tables(50000, 5, value_kind=PopEvalValueKind.REALISTIC)
    g = eng.popeval_generate_population(t, 9, seed=5, invalid_per_candidate=2)
    r = eng.popeval_benchmark(mode, t, g, repetitions=8, warmup_runs=1)
    assert r.status == Status.OK, r.message
    assert r.valid and r.validated and r.validated_runs == 8 and r.first_failed_run == -1
    assert not r.exact and 0.0 <= r.max_error_ratio <= 1.0


# ------------------------------------------------------ benchmark protocol
@pytest.mark.parametrize("mode", list(PopEvalMode))
def test_benchmark_protocol(eng, cuda_available, mode):
    need(mode, cuda_available)
    n, P = 4099, 13
    t = eng.popeval_generate_tables(n, 9, value_kind=PopEvalValueKind.EXACT)
    g = populations(eng, t, 9)
    spec = popeval_spec(P, exact_validation=1)
    r, out = eng.popeval_benchmark(mode, t, g, spec, repetitions=8, warmup_runs=2,
                                   return_output=True)
    assert r.status == Status.OK and r.valid and r.exact, r.message
    assert r.compute.samples == 8 and r.end_to_end.samples == 8 and r.warmup_runs == 2
    assert r.validated_runs == 8 and r.first_failed_run == -1 and r.max_error_ratio == 0.0
    assert r.compute_q.valid and r.end_to_end_q.valid and r.compute_q.samples == 8
    assert r.compute_q.q1_ms <= r.compute.median_ms <= r.compute_q.q3_ms
    assert r.throughput_mitems == pytest.approx(P * n / (r.compute.median_ms * 1e-3) / 1e6)
    assert r.resolved["population"] == P and r.n_items == n and r.population == P
    assert np.array_equal(out, pe.oracle_for(t, g).astype(np.float64))
    if mode.is_cuda:
        assert r.h2d.samples == 8 and r.d2h.samples == 8 and r.threads_used == 0
        assert r.block_size == r.resolved["cuda_block_size"] and r.grid_size == r.resolved["grid_items"]
        assert r.regs_per_thread > 0 and r.local_bytes >= 0
        assert r.end_to_end.median_ms >= r.compute.median_ms
        assert r.device_bytes > 0
    else:
        assert r.h2d.samples == 0 and r.d2h.samples == 0
        assert r.end_to_end.median_ms == r.compute.median_ms
        assert r.regs_per_thread == -1 and r.local_bytes == -1 and r.h2d_bytes_per_run == 0
        assert r.threads_used >= 1
    # Fewer than 8 samples: quartiles are flagged as not meaningful.
    r = eng.popeval_benchmark(mode, t, g, spec, repetitions=5, warmup_runs=0)
    assert r.status == Status.OK and r.compute.samples == 5 and not r.compute_q.valid


@pytest.mark.parametrize("mode", list(PopEvalMode))
def test_failed_validation_keeps_timings(eng, cuda_available, mode):
    need(mode, cuda_available)
    t = eng.popeval_generate_tables(257, 4, value_kind=PopEvalValueKind.EXACT)
    g = populations(eng, t, 4)
    ref = pe.oracle_for(t, g).astype(np.float64)
    ref[6, pe.A_MOVED] += 1.0                               # wrong expectation
    r = eng.popeval_benchmark(mode, t, g, popeval_spec(13, exact_validation=1), repetitions=4,
                              warmup_runs=1, reference=ref)
    assert r.status == Status.VALIDATION_FAILED and not r.valid and r.validated
    assert r.compute.samples == 4 and r.validated_runs == 4 and r.first_failed_run == 0
    assert "MOVED" in r.message and "candidate 6" in r.message
    # Error-bound mode rejects a count that is off by one.
    ref = pe.oracle_for(t, g).astype(np.float64)
    ref[12, pe.A_INVALID] -= 1.0
    r = eng.popeval_benchmark(mode, t, g, popeval_spec(13), repetitions=2, warmup_runs=0,
                              reference=ref)
    assert r.status == Status.VALIDATION_FAILED and "INVALID" in r.message


@pytest.mark.parametrize("mode", list(PopEvalMode))
def test_n1_and_single_candidate(eng, cuda_available, mode):
    need(mode, cuda_available)
    t = eng.popeval_generate_tables(1, 2, value_kind=PopEvalValueKind.EXACT)
    for genes in ([[0]], [[1]], [[2]], [[3]], [[255]]):
        g = np.array(genes, dtype=np.uint8)
        got = eng.popeval_compute(mode, t, g)
        assert np.array_equal(got, pe.oracle_for(t, g).astype(np.float64)), genes


def test_unvalidated_benchmark(eng):
    t = eng.popeval_generate_tables(100, 1, value_kind=PopEvalValueKind.EXACT)
    g = eng.popeval_generate_population(t, 2)
    r = eng.popeval_benchmark(PopEvalMode.SEQUENTIAL, t, g, validate=False, repetitions=2)
    assert r.status == Status.OK and not r.validated and not r.valid and r.validated_runs == 0
    assert r.compute.samples == 2


# ----------------------------------------------------------------- OpenMP
def test_openmp_threads_and_determinism(eng):
    if PopEvalMode.OPENMP not in IMPLEMENTED:
        pytest.skip("OpenMP mode not implemented yet")
    t = eng.popeval_generate_tables(100003, 21, value_kind=PopEvalValueKind.REALISTIC)
    g = populations(eng, t, 21)
    seq = eng.popeval_compute(PopEvalMode.SEQUENTIAL, t, g)
    for sched in (1, 2):
        # Population-parallel: each candidate is summed by one thread in item
        # order, exactly like the sequential mode -> bit-identical.
        got = eng.popeval_compute(PopEvalMode.OPENMP, t, g,
                                  popeval_spec(13, omp_strategy=1, omp_schedule=sched), threads=5)
        assert np.array_equal(got, seq), sched
    # Item-parallel, static: same team, same partition -> run-to-run identical.
    spec = popeval_spec(13, omp_strategy=2, omp_schedule=1)
    a = eng.popeval_compute(PopEvalMode.OPENMP, t, g, spec, threads=6)
    b = eng.popeval_compute(PopEvalMode.OPENMP, t, g, spec, threads=6)
    assert np.array_equal(a, b)
    for strategy in (1, 2):
        for threads in (1, 4, 16):
            r = eng.popeval_benchmark(PopEvalMode.OPENMP, t, g,
                                      popeval_spec(13, omp_strategy=strategy), threads=threads,
                                      repetitions=2, warmup_runs=0)
            assert r.status == Status.OK and r.threads_used == threads, (strategy, threads, r.message)
            assert r.resolved["omp_strategy"] == strategy


def test_openmp_more_threads_than_work(eng):
    if PopEvalMode.OPENMP not in IMPLEMENTED:
        pytest.skip("OpenMP mode not implemented yet")
    t = eng.popeval_generate_tables(5, 8, value_kind=PopEvalValueKind.EXACT)
    g = eng.popeval_generate_population(t, 2, seed=8, invalid_per_candidate=1)
    oracle = pe.oracle_for(t, g).astype(np.float64)
    for strategy in (1, 2):
        for sched in (1, 2):
            got = eng.popeval_compute(PopEvalMode.OPENMP, t, g,
                                      popeval_spec(2, omp_strategy=strategy, omp_schedule=sched),
                                      threads=16)
            assert np.array_equal(got, oracle), (strategy, sched)


# ------------------------------------------------------------- CUDA basic
def test_cuda_basic_s0_protocol(eng, cuda_available):
    need(PopEvalMode.CUDA_BASIC, cuda_available)
    n, P = 100003, 13
    t = eng.popeval_generate_tables(n, 31, value_kind=PopEvalValueKind.REALISTIC)
    g = populations(eng, t, 31)
    # Fixed reduction order: repeated runs are bit-identical, also on realistic tables.
    a = eng.popeval_compute(PopEvalMode.CUDA_BASIC, t, g)
    b = eng.popeval_compute(PopEvalMode.CUDA_BASIC, t, g)
    assert np.array_equal(a, b)
    r = eng.popeval_benchmark(PopEvalMode.CUDA_BASIC, t, g, repetitions=3, warmup_runs=1)
    assert r.status == Status.OK and r.valid, r.message
    assert r.h2d_bytes_per_run == 4 * P * n + 72 * n          # int32 genes + AoS tables every run
    assert r.table_upload_ms == 0.0 and r.setup_ms > 0.0
    assert r.regs_per_thread > 0 and r.local_bytes >= 0
    assert (r.resolved["gene_bytes"], r.resolved["tables"], r.resolved["layout"]) == (4, 2, 1)


# --------------------------------------------------------- CUDA optimized
S0_SWITCHES = dict(cand_tile=1, layout=1, gene_bytes=4, block_reduce=1, final_reduce=1, tables=2)


def test_cuda_opt_s0_switches_match_baseline(eng, cuda_available):
    """Mode 3 with the S0 switches has mode 2's arithmetic and reduction order:
    bit-identical results, also on realistic tables."""
    need(PopEvalMode.CUDA_OPTIMIZED, cuda_available)
    t = eng.popeval_generate_tables(100003, 41, profile=1, value_kind=PopEvalValueKind.REALISTIC)
    g = populations(eng, t, 41)
    for block, grid in ((256, 0), (96, 7), (1024, 3)):
        geo = dict(cuda_block_size=block, grid_items=grid)
        base = eng.popeval_compute(PopEvalMode.CUDA_BASIC, t, g, popeval_spec(13, **geo))
        opt = eng.popeval_compute(PopEvalMode.CUDA_OPTIMIZED, t, g, popeval_spec(13, **geo, **S0_SWITCHES))
        assert np.array_equal(base, opt), geo


def test_cuda_opt_transfers_and_attributes(eng, cuda_available):
    need(PopEvalMode.CUDA_OPTIMIZED, cuda_available)
    n, P = 50021, 13
    t = eng.popeval_generate_tables(n, 43, value_kind=PopEvalValueKind.EXACT)
    g = populations(eng, t, 43)
    for layout, table_bytes in ((1, 72 * n), (2, 68 * n)):
        for gene, gb in ((1, 1), (4, 4)):
            for tables in (1, 2):
                spec = popeval_spec(P, layout=layout, gene_bytes=gene, tables=tables, exact_validation=1)
                r = eng.popeval_benchmark(PopEvalMode.CUDA_OPTIMIZED, t, g, spec, repetitions=2,
                                          warmup_runs=0)
                assert r.status == Status.OK and r.valid, r.message
                expected = gb * P * n + (table_bytes if tables == 2 else 0)
                assert r.h2d_bytes_per_run == expected, (layout, gene, tables)
                assert (r.table_upload_ms > 0.0) == (tables == 1)
                assert r.regs_per_thread > 0 and r.local_bytes >= 0
                assert r.resolved["layout"] == layout and r.resolved["gene_bytes"] == gene
    # Defaults (provisional): T 2, SoA, uint8 genes, resident tables, shuffle, two-stage.
    r = eng.popeval_benchmark(PopEvalMode.CUDA_OPTIMIZED, t, g, repetitions=2, warmup_runs=0)
    assert r.status == Status.OK and r.h2d_bytes_per_run == P * n and r.table_upload_ms > 0.0


def test_cuda_opt_two_stage_deterministic_and_atomics_bounded(eng, cuda_available):
    need(PopEvalMode.CUDA_OPTIMIZED, cuda_available)
    n = 100003
    t = eng.popeval_generate_tables(n, 47, value_kind=PopEvalValueKind.REALISTIC)
    g = populations(eng, t, 47)
    ref = eng.popeval_reference(t, g)
    for T in (1, 2, 4, 8):
        spec = popeval_spec(13, cand_tile=T)
        a = eng.popeval_compute(PopEvalMode.CUDA_OPTIMIZED, t, g, spec)
        b = eng.popeval_compute(PopEvalMode.CUDA_OPTIMIZED, t, g, spec)
        assert np.array_equal(a, b), T                       # fixed order: run-to-run identical
        at = eng.popeval_compute(PopEvalMode.CUDA_OPTIMIZED, t, g,
                                 popeval_spec(13, cand_tile=T, final_reduce=2))
        c = pe.compare_aggregates(at, ref, n, exact=False)
        assert c.valid and c.max_error_ratio <= 1.0, (T, c)
