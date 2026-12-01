"""Python-side tests of the native sorting implementations (Phase 4).

Complements core/tools/selftest_sorting.cpp: exercises the ctypes bindings
and compares every mode with independent references (NumPy's sort for order,
collections.Counter for the multiset), including the CUDA-unavailable path in
a subprocess with the GPU hidden.

Run:  python -m pytest tests -v
"""
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from engine import metrics
from engine.native import NativeError, SortDistribution, SortMode, Status, load
from engine.runner import run_sorting_experiment

ROOT = Path(__file__).resolve().parent.parent
SEED = 31337
I32 = np.iinfo(np.int32)


@pytest.fixture(scope="module")
def eng():
    return load()


@pytest.fixture(scope="module")
def cuda_available(eng):
    return eng.cuda_probe().available


def _modes(cuda_available):
    return list(SortMode) if cuda_available else [SortMode.SEQUENTIAL, SortMode.OPENMP]


def assert_all_modes_sort(eng, cuda_available, x, threads=4, multiset=False):
    x = np.asarray(x, dtype=np.int32)
    original = x.copy()
    expected = np.sort(x, kind="stable")
    for mode in _modes(cuda_available):
        out = eng.sort_compute(mode, x, threads=threads)
        assert out.dtype == np.int32 and out.shape == x.shape, mode.label
        assert np.array_equal(out, expected), (mode.label, np.flatnonzero(out != expected)[:5])
        assert np.all(out[:-1] <= out[1:]), mode.label                    # non-decreasing
        if multiset:                                                      # exact multiset
            assert Counter(out.tolist()) == Counter(x.tolist()), mode.label
    assert np.array_equal(x, original)                                    # input untouched


# ---------------------------------------------------------------- generator
def test_generator_properties(eng):
    n = 100_003
    for d in SortDistribution:
        a = eng.sort_generate(n, d, SEED)
        assert np.array_equal(a, eng.sort_generate(n, d, SEED)), d.label   # reproducible
        assert a.dtype == np.int32 and a.size == n
    u = eng.sort_generate(n, SortDistribution.UNIFORM, SEED)
    assert u.min() < -2**30 and u.max() > 2**30                            # spans int32
    assert not np.array_equal(u, eng.sort_generate(n, SortDistribution.UNIFORM, SEED + 1))
    s = eng.sort_generate(n, SortDistribution.SORTED, SEED)
    assert np.all(s[:-1] <= s[1:])
    r = eng.sort_generate(n, SortDistribution.REVERSE, SEED)
    assert np.all(r[:-1] >= r[1:])
    ns = eng.sort_generate(n, SortDistribution.NEARLY_SORTED, SEED)
    out_of_place = np.count_nonzero(ns != np.sort(ns))
    assert 0 < out_of_place <= 2 * (n // 100)                              # ~1% disturbed
    d = eng.sort_generate(n, SortDistribution.DUPLICATES, SEED)
    assert len(np.unique(d)) == 16 and I32.min in d and I32.max in d and 0 in d
    m = eng.sort_generate(n, SortDistribution.MIXED_SIGN, SEED)
    assert m.min() >= -1_000_000 and m.max() <= 1_000_000 and (m < 0).any() and (m > 0).any()


# ------------------------------------------------------------- correctness
@pytest.mark.parametrize("dist", list(SortDistribution))
@pytest.mark.parametrize("n", [1, 2, 3, 7, 1000, 1023, 1024, 1025, 10_007, 100_000])
def test_all_modes_grid(eng, cuda_available, dist, n):
    assert_all_modes_sort(eng, cuda_available, eng.sort_generate(n, dist, SEED + n), multiset=n <= 10_007)


@pytest.mark.parametrize("dist", list(SortDistribution))
def test_large_inputs(eng, cuda_available, dist):
    assert_all_modes_sort(eng, cuda_available, eng.sort_generate(10_000_000, dist, SEED), threads=0)


@pytest.mark.parametrize("values", [
    [I32.min],
    [I32.max, I32.min],
    [5, -5],
    [0, 0, 0],
    [I32.max, 0, I32.min, -1, 1, I32.min + 1, I32.max - 1, I32.min, I32.max, 0, -1],
    list(range(10, -11, -1)),          # odd length, negatives, zero
])
def test_special_values(eng, cuda_available, values):
    assert_all_modes_sort(eng, cuda_available, values, multiset=True)


def test_duplicate_heavy_and_negative(eng, cuda_available):
    rng = np.random.default_rng(5)
    assert_all_modes_sort(eng, cuda_available, rng.integers(-3, 3, 200_001), multiset=True)
    assert_all_modes_sort(eng, cuda_available, -rng.integers(1, 2**31, 65_537), multiset=True)
    alt = np.where(np.arange(100_001) % 2 == 0, I32.min, I32.max)
    assert_all_modes_sort(eng, cuda_available, alt, multiset=True)


def test_empty_input(eng, cuda_available):
    empty = np.array([], dtype=np.int32)
    for mode in _modes(cuda_available):
        assert eng.sort_compute(mode, empty).size == 0
        r = eng.sort_benchmark(mode, empty)
        assert r.ok and r.valid and r.n == 0 and r.compute.samples == 0, mode.label


@pytest.mark.parametrize("threads", [1, 2, 3, 5, 7, 8, 13, 16])
def test_openmp_thread_counts(eng, threads):
    x = eng.sort_generate(1_000_003, SortDistribution.UNIFORM, SEED)
    r = eng.sort_benchmark(SortMode.OPENMP, x, repetitions=2, threads=threads,
                           reference=np.sort(x), return_output=True)
    assert r.ok and r.valid and r.threads_used == threads and r.chunks == threads
    assert r.merge_rounds == int(np.ceil(np.log2(threads)))
    assert np.array_equal(r.output, np.sort(x))


def test_openmp_fewer_elements_than_threads(eng):
    for n in (1, 2, 5):
        x = np.arange(n, 0, -1, dtype=np.int32)
        r = eng.sort_benchmark(SortMode.OPENMP, x, threads=16, return_output=True)
        assert r.ok and r.valid and r.chunks == n, n
        assert np.array_equal(r.output, np.sort(x))


def test_int64_input_checked(eng):
    assert np.array_equal(eng.sort_compute(SortMode.SEQUENTIAL, np.array([3, -1, 2], dtype=np.int64)),
                          [-1, 2, 3])
    with pytest.raises(ValueError):
        eng.sort_compute(SortMode.SEQUENTIAL, np.array([2**40, 1]))       # would wrap


# ----------------------------------------------------------------- timings
def test_cpu_timing_fields(eng):
    x = eng.sort_generate(200_000, SortDistribution.UNIFORM, SEED)
    r = eng.sort_benchmark(SortMode.SEQUENTIAL, x, repetitions=4, warmup_runs=1)
    assert r.ok and r.valid and r.threads_used == 1 and r.compute.samples == 4
    assert r.end_to_end.median_ms == r.compute.median_ms
    assert r.h2d.samples == 0 and r.d2h.samples == 0 and r.kernel_launches == 0
    assert r.throughput_melems == pytest.approx(x.size / (r.compute.median_ms * 1e-3) / 1e6)
    # each repetition sorts the UNSORTED input: an already-sorted input is much
    # faster, so the median would collapse if the input were not restored
    s = eng.sort_benchmark(SortMode.SEQUENTIAL, np.sort(x), repetitions=4, warmup_runs=1)
    assert s.compute.median_ms < r.compute.median_ms


@pytest.mark.parametrize("mode,passes,bits", [
    (SortMode.CUDA_RADIX_BASIC, 32, 1),
    (SortMode.CUDA_RADIX_OPTIMIZED, 8, 4),
])
def test_cuda_timing_and_pass_fields(eng, cuda_available, mode, passes, bits):
    if not cuda_available:
        pytest.skip("CUDA unavailable")
    x = eng.sort_generate(1_000_003, SortDistribution.MIXED_SIGN, SEED)
    r = eng.sort_benchmark(mode, x, repetitions=3, warmup_runs=2, return_output=True)
    assert r.ok and r.valid, r.message
    for st in (r.compute, r.h2d, r.d2h, r.end_to_end):
        assert st.samples == 3 and st.median_ms > 0
    assert r.end_to_end.median_ms >= r.compute.median_ms
    assert r.passes == passes and r.bits_per_pass == bits and r.threads_used == 0
    assert r.kernel_launches > passes                      # flips + per-pass kernels + scans
    assert r.grid_size == (np.ceil(x.size / 256) if bits == 1 else np.ceil(x.size / 1024))
    assert np.array_equal(r.output, np.sort(x))            # really copied back


def test_cuda_variants_are_different_algorithms(eng, cuda_available):
    if not cuda_available:
        pytest.skip("CUDA unavailable")
    x = eng.sort_generate(4_000_000, SortDistribution.UNIFORM, SEED)
    b = eng.sort_benchmark(SortMode.CUDA_RADIX_BASIC, x, repetitions=3)
    o = eng.sort_benchmark(SortMode.CUDA_RADIX_OPTIMIZED, x, repetitions=3)
    assert b.ok and o.ok
    assert (b.passes, b.bits_per_pass) != (o.passes, o.bits_per_pass)
    assert b.kernel_launches > 4 * o.kernel_launches       # 32 passes vs 8 passes
    assert o.compute.median_ms < b.compute.median_ms        # optimisation is measurable


# ------------------------------------------------------------------ errors
def test_invalid_inputs(eng):
    x = eng.sort_generate(1000, SortDistribution.UNIFORM, SEED)
    with pytest.raises(ValueError):
        eng.sort_compute(SortMode.SEQUENTIAL, np.zeros((3, 3), dtype=np.int32))
    with pytest.raises(ValueError):
        eng.sort_compute(SortMode.SEQUENTIAL, np.array([0.5, 1.5]))
    for bad_mode in (-1, 4, 42):
        with pytest.raises(NativeError) as exc:
            eng.sort_compute(bad_mode, x)
        assert exc.value.status == Status.INVALID_ARGUMENT
        assert eng.sort_benchmark(bad_mode, x).status == Status.INVALID_ARGUMENT
    assert eng.sort_benchmark(SortMode.SEQUENTIAL, x, repetitions=0).status == Status.INVALID_ARGUMENT
    assert eng.sort_benchmark(SortMode.OPENMP, x, warmup_runs=-1).status == Status.INVALID_ARGUMENT
    for bad_dist in (-1, 6, 99):
        with pytest.raises(NativeError) as exc:
            eng.sort_generate(10, bad_dist)
        assert exc.value.status == Status.INVALID_ARGUMENT
    with pytest.raises(ValueError):
        eng.sort_benchmark(SortMode.SEQUENTIAL, x, reference=np.sort(x)[:-1])


def test_null_pointers_and_sizes_rejected_natively(eng):
    import ctypes
    from engine.native import PclBenchConfig, PclSortResult, _iptr
    lib = eng._lib
    x = eng.sort_generate(10, SortDistribution.UNIFORM, SEED)
    out = np.empty_like(x)
    cfg = PclBenchConfig(repetitions=1, warmup_runs=0, num_threads=0, validate=1)
    res = PclSortResult()
    assert lib.pcl_sort_benchmark(0, None, 10, ctypes.byref(cfg), None, None,
                                  ctypes.byref(res)) == Status.INVALID_ARGUMENT
    assert lib.pcl_sort_benchmark(0, _iptr(x), -1, ctypes.byref(cfg), None, None,
                                  ctypes.byref(res)) == Status.INVALID_ARGUMENT
    assert lib.pcl_sort_benchmark(0, _iptr(x), 2**31, ctypes.byref(cfg), None, None,
                                  ctypes.byref(res)) == Status.INVALID_ARGUMENT
    assert lib.pcl_sort_benchmark(0, _iptr(x), 10, None, None, None,
                                  ctypes.byref(res)) == Status.INVALID_ARGUMENT
    assert lib.pcl_sort_benchmark(0, _iptr(x), 10, ctypes.byref(cfg), None, _iptr(x),
                                  ctypes.byref(res)) == Status.INVALID_ARGUMENT     # out aliases in
    assert lib.pcl_sort_compute(0, _iptr(x), None, 10, 0, None, 0) == Status.INVALID_ARGUMENT
    assert lib.pcl_sort_compute(0, None, _iptr(out), 10, 0, None, 0) == Status.INVALID_ARGUMENT
    assert lib.pcl_sort_generate(None, 10, 0, 1) == Status.INVALID_ARGUMENT


def test_incorrect_reference_detected(eng, cuda_available):
    x = eng.sort_generate(10_000, SortDistribution.MIXED_SIGN, SEED)
    ref = np.sort(x)
    ref[[10, 9000]] = ref[[9000, 10]]       # wrong reference
    for mode in _modes(cuda_available):
        r = eng.sort_benchmark(mode, x, repetitions=1, reference=ref)
        assert r.status == Status.VALIDATION_FAILED, mode.label
        assert not r.matches_reference and r.is_sorted and r.is_permutation
        assert r.mismatches == 2 and r.first_mismatch == 10
        assert r.compute.samples == 1        # timings still reported


# --------------------------------------------------------- runner / metrics
def test_runner_and_metrics(eng, cuda_available):
    exp = run_sorting_experiment(1_000_000, distribution=SortDistribution.NEARLY_SORTED, threads=4,
                                 repetitions=2, engine=eng, return_output=True)
    rows = {r["mode"]: r for r in exp.summary_rows()}
    assert set(rows) == {"sequential", "openmp", "cuda_radix_basic", "cuda_radix_optimized"}
    assert rows["sequential"]["speedup"] == pytest.approx(1.0)
    assert rows["openmp"]["efficiency"] == pytest.approx(rows["openmp"]["speedup"] / 4)
    assert rows["openmp"]["chunks"] == 4
    for r in exp.results:
        if r.ok:
            assert np.array_equal(r.output, exp.reference)
    for label, passes in (("cuda_radix_basic", 32), ("cuda_radix_optimized", 8)):
        row = rows[label]
        if cuda_available:
            assert row["status"] == "OK" and row["valid"] and row["efficiency"] is None
            assert row["passes"] == passes
            seq = rows["sequential"]["compute_median_ms"]
            assert row["speedup"] == pytest.approx(seq / row["end_to_end_ms"])     # end-to-end
            assert row["kernel_speedup"] == pytest.approx(seq / row["compute_median_ms"])
        else:
            assert row["status"] == "CUDA_UNAVAILABLE" and row["speedup"] is None
    assert "Melem/s" in metrics.format_table(exp.summary_rows())


def test_runner_cli_sorting():
    proc = subprocess.run([sys.executable, "-m", "engine.runner", "--problem", "sorting",
                           "--lengths", "5000,20001", "--distribution", "reverse,duplicates",
                           "--reps", "2", "--warmup", "0", "--threads", "3"],
                          cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("sort: n=") == 4 and "warm-up=0" in proc.stdout


# ------------------------------------------------------- CUDA unavailable
_HIDDEN_GPU_SCRIPT = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from engine.native import load, SortMode, SortDistribution, NativeError
from engine.runner import run_sorting_experiment
eng = load()
x = eng.sort_generate(5000, SortDistribution.UNIFORM, 3)
out = {"available": eng.cuda_probe().available}
r = eng.sort_benchmark(SortMode.CUDA_RADIX_OPTIMIZED, x, repetitions=1)
out["bench_status"] = r.status.name
out["bench_samples"] = r.compute.samples
try:
    eng.sort_compute(SortMode.CUDA_RADIX_BASIC, x)
    out["compute"] = "returned a result"
except NativeError as e:
    out["compute"] = e.status.name
exp = run_sorting_experiment(5000, repetitions=1, engine=eng)
out["rows"] = {row["mode"]: row["status"] for row in exp.summary_rows()}
print(json.dumps(out))
"""


def test_cuda_unavailable_is_reported_not_faked():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    proc = subprocess.run([sys.executable, "-c", _HIDDEN_GPU_SCRIPT, str(ROOT)], env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["available"] is False
    assert out["bench_status"] == "CUDA_UNAVAILABLE" and out["bench_samples"] == 0
    assert out["compute"] == "CUDA_UNAVAILABLE"
    assert out["rows"] == {"sequential": "OK", "openmp": "OK",
                           "cuda_radix_basic": "CUDA_UNAVAILABLE",
                           "cuda_radix_optimized": "CUDA_UNAVAILABLE"}


def test_selftest_exit_code_without_gpu():
    exe = ROOT / "build" / "bin" / "pcl_selftest.exe"
    if not exe.is_file():
        pytest.skip("pcl_selftest.exe not built")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    proc = subprocess.run([str(exe), "--only", "sorting", "--no-bench"], env=env,
                          capture_output=True, text=True, timeout=900)
    assert proc.returncode == 2, proc.stdout[-2000:]
    assert "cuda_radix_basic=N/A" in proc.stdout and "cuda_radix_optimized=N/A" in proc.stdout
