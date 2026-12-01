"""Python-side tests of the native histogram (Phase 3).

Complements core/tools/selftest_histogram.cpp: exercises the ctypes bindings
and compares every mode with an INDEPENDENT NumPy reference (exact integer bin
edges + searchsorted), including the CUDA-unavailable path in a subprocess.

Run:  python -m pytest tests -v
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from engine import metrics
from engine.native import (HIST_DEFAULT_RANGE, Distribution, HistMode, NativeError, Status,
                           load)
from engine.runner import run_histogram_experiment

ROOT = Path(__file__).resolve().parent.parent
SEED = 777
LO, HI = HIST_DEFAULT_RANGE
I32 = np.iinfo(np.int32)


@pytest.fixture(scope="module")
def eng():
    return load()


@pytest.fixture(scope="module")
def cuda_available(eng):
    return eng.cuda_probe().available


def _modes(cuda_available):
    return list(HistMode) if cuda_available else [HistMode.SEQUENTIAL, HistMode.OPENMP]


def numpy_histogram(x: np.ndarray, bins: int, lo: int, hi: int):
    """Independent reference: bin b starts at lo + ceil(b*W/bins) (exact
    Python integers), values are placed with searchsorted."""
    w = hi - lo + 1
    edges = np.array([lo + -(-b * w // bins) for b in range(bins)], dtype=np.int64)
    x64 = x.astype(np.int64)
    inside = (x64 >= lo) & (x64 <= hi)
    idx = np.searchsorted(edges, x64[inside], side="right") - 1
    counts = np.bincount(idx, minlength=bins).astype(np.uint64)
    return counts, int((~inside).sum())


def boundary_values(bins: int, lo: int, hi: int) -> np.ndarray:
    w = hi - lo + 1
    vals = []
    for b in range(bins + 1):
        e = lo + -(-b * w // bins)
        vals += [e - 1, e, e + 1]
    vals += [lo, hi, lo - 1, hi + 1, I32.min, I32.max]
    v = np.array(vals, dtype=np.int64)
    return v[(v >= I32.min) & (v <= I32.max)].astype(np.int32)


def assert_all_modes(eng, cuda_available, x, bins, lo=LO, hi=HI, threads=4):
    expected, exp_oor = numpy_histogram(x, bins, lo, hi)
    for mode in _modes(cuda_available):
        counts, oor = eng.hist_compute(mode, x, bins, (lo, hi), threads=threads)
        assert np.array_equal(counts, expected), (mode.label, bins, np.flatnonzero(counts != expected)[:5])
        assert oor == exp_oor, mode.label
        assert int(counts.sum()) + oor == x.size, mode.label   # nothing lost or double counted


# ---------------------------------------------------------------- generator
def test_generator_is_deterministic_and_in_range(eng):
    for d in Distribution:
        a = eng.hist_generate(50_000, d, (-500, 499), SEED)
        b = eng.hist_generate(50_000, d, (-500, 499), SEED)
        c = eng.hist_generate(50_000, d, (-500, 499), SEED + 1)
        assert np.array_equal(a, b) and not np.array_equal(a, c), d.label
        assert a.min() >= -500 and a.max() <= 499, d.label


def test_distribution_shapes(eng):
    n, bins = 1_000_000, 16
    shares = {}
    for d in Distribution:
        x = eng.hist_generate(n, d, HIST_DEFAULT_RANGE, SEED)
        counts, _ = numpy_histogram(x, bins, LO, HI)
        shares[d] = counts / n
    assert shares[Distribution.UNIFORM].max() < 0.07                      # ~1/16 each
    normal = shares[Distribution.NORMAL]
    assert normal[7] + normal[8] > 0.4 and normal[0] < 0.001               # peaked in the middle
    skew = shares[Distribution.SKEWED]
    assert skew[0] > 0.35 and np.all(np.diff(skew) <= 0)                   # (1/16)^(1/3) ~ 0.40
    conc = shares[Distribution.CONCENTRATED]
    assert conc.max() > 0.95                                               # 95% + uniform share
    x = eng.hist_generate(n, Distribution.CONCENTRATED, HIST_DEFAULT_RANGE, SEED)
    assert abs(np.mean(x == LO + (HI - LO + 1) // 3) - 0.95) < 0.002       # one single value


# ------------------------------------------------------------- correctness
@pytest.mark.parametrize("dist", list(Distribution))
@pytest.mark.parametrize("bins", [16, 64, 256, 1024])
@pytest.mark.parametrize("n", [1, 10_000, 100_003])
def test_modes_match_reference_grid(eng, cuda_available, dist, bins, n):
    x = eng.hist_generate(n, dist, HIST_DEFAULT_RANGE, SEED + bins)
    assert_all_modes(eng, cuda_available, x, bins)


@pytest.mark.parametrize("dist", list(Distribution))
def test_large_inputs(eng, cuda_available, dist):
    x = eng.hist_generate(10_000_000, dist, HIST_DEFAULT_RANGE, SEED)
    assert_all_modes(eng, cuda_available, x, 256, threads=0)


@pytest.mark.parametrize("bins,lo,hi", [
    (64, 0, 999),               # W = 1000 not divisible by 64
    (16, -1000, 999),           # negative range
    (1024, I32.min, I32.max),   # W = 2^32: 64-bit bin arithmetic
    (1, I32.min, I32.max),      # W = 2^32, single bin
    (7, -3, 3),                 # bins == W
])
def test_boundaries_and_extremes(eng, cuda_available, bins, lo, hi):
    x = boundary_values(bins, lo, hi)
    assert_all_modes(eng, cuda_available, x, bins, lo, hi)


def test_min_and_max_land_in_first_and_last_bin(eng, cuda_available):
    x = np.array([LO] * 5 + [HI] * 3, dtype=np.int32)
    for mode in _modes(cuda_available):
        counts, oor = eng.hist_compute(mode, x, 256)
        assert counts[0] == 5 and counts[-1] == 3 and counts.sum() == 8 and oor == 0, mode.label


def test_out_of_range_and_empty_bins(eng, cuda_available):
    x = eng.hist_generate(1_000_003, Distribution.UNIFORM, (I32.min, I32.max), SEED)
    assert_all_modes(eng, cuda_available, x, 256)               # ~99.98% out of range
    y = np.full(77_777, 12345, dtype=np.int32)                  # one value -> one bin
    for mode in _modes(cuda_available):
        counts, _ = eng.hist_compute(mode, y, 1024)
        assert np.count_nonzero(counts) == 1 and counts.sum() == y.size, mode.label


@pytest.mark.parametrize("bins", [2048, 4096, 8192, 8193, 65536])
def test_large_bin_counts(eng, cuda_available, bins):
    x = eng.hist_generate(500_001, Distribution.SKEWED, HIST_DEFAULT_RANGE, SEED)
    assert_all_modes(eng, cuda_available, x, bins)


@pytest.mark.parametrize("threads", [1, 2, 3, 7, 8, 16])
def test_openmp_thread_counts(eng, threads):
    x = eng.hist_generate(1_000_003, Distribution.CONCENTRATED, HIST_DEFAULT_RANGE, SEED)
    expected, _ = numpy_histogram(x, 256, LO, HI)
    r = eng.hist_benchmark(HistMode.OPENMP, x, 256, repetitions=2, threads=threads,
                           reference=expected, return_counts=True)
    assert r.ok and r.valid and r.threads_used == threads
    assert np.array_equal(r.counts, expected)


def test_numpy_int64_input_is_accepted_and_checked(eng):
    x = np.arange(1000, dtype=np.int64)
    counts, _ = eng.hist_compute(HistMode.SEQUENTIAL, x, 10, (0, 999))
    assert np.all(counts == 100)
    with pytest.raises(ValueError):
        eng.hist_compute(HistMode.SEQUENTIAL, np.array([2**40]), 10, (0, 999))   # would wrap


# ----------------------------------------------------------------- timings
def test_cpu_timing_fields(eng):
    x = eng.hist_generate(200_000, Distribution.NORMAL, HIST_DEFAULT_RANGE, SEED)
    r = eng.hist_benchmark(HistMode.SEQUENTIAL, x, 64, repetitions=4, warmup_runs=1)
    assert r.ok and r.valid and r.threads_used == 1 and r.compute.samples == 4
    assert r.end_to_end.median_ms == r.compute.median_ms
    assert r.h2d.samples == 0 and r.d2h.samples == 0 and r.kernel_launches == 0
    assert r.total_count == x.size and r.out_of_range == 0 and r.bins == 64
    assert r.throughput_melems == pytest.approx(x.size / (r.compute.median_ms * 1e-3) / 1e6)


@pytest.mark.parametrize("mode,bins,replicas,windows", [
    (HistMode.CUDA_GLOBAL_ATOMIC, 256, 0, 0),
    (HistMode.CUDA_SHARED, 16, 8, 1),
    (HistMode.CUDA_SHARED, 1024, 8, 1),
    (HistMode.CUDA_SHARED, 2048, 4, 1),
    (HistMode.CUDA_SHARED, 8192, 1, 1),
    (HistMode.CUDA_SHARED, 65536, 1, 8),
])
def test_cuda_timing_and_launch_fields(eng, cuda_available, mode, bins, replicas, windows):
    if not cuda_available:
        pytest.skip("CUDA unavailable")
    x = eng.hist_generate(1_000_000, Distribution.UNIFORM, HIST_DEFAULT_RANGE, SEED)
    r = eng.hist_benchmark(mode, x, bins, repetitions=3, warmup_runs=2, return_counts=True)
    assert r.ok and r.valid, r.message
    for st in (r.compute, r.h2d, r.d2h, r.end_to_end):
        assert st.samples == 3 and st.median_ms > 0
    assert r.end_to_end.median_ms >= r.compute.median_ms
    assert r.threads_used == 0 and r.block_size == 256
    assert r.replicas == replicas and r.bin_windows == windows
    if mode == HistMode.CUDA_GLOBAL_ATOMIC:
        assert r.grid_size == math.ceil(1_000_000 / 256) and r.kernel_launches == 1
        assert r.shared_mem_bytes == 0
    else:
        info = eng.cuda_probe()
        assert r.grid_size == info.multiprocessors * 4      # fixed grid, grid-stride loop
        assert r.kernel_launches == windows
        assert r.shared_mem_bytes == (replicas * min(bins, 8192) + 1) * 4
    # counts really came back from the device
    expected, _ = numpy_histogram(x, bins, LO, HI)
    assert np.array_equal(r.counts, expected)


# ------------------------------------------------------------------ errors
def test_invalid_inputs(eng):
    x = eng.hist_generate(1000, Distribution.UNIFORM, HIST_DEFAULT_RANGE, SEED)
    with pytest.raises(ValueError):
        eng.hist_compute(HistMode.SEQUENTIAL, np.zeros((3, 3), dtype=np.int32), 4)
    with pytest.raises(ValueError):
        eng.hist_compute(HistMode.SEQUENTIAL, np.array([], dtype=np.int32), 4)
    with pytest.raises(ValueError):
        eng.hist_compute(HistMode.SEQUENTIAL, np.array([0.5, 1.5]), 4)          # not integers
    for bins, rng in [(0, HIST_DEFAULT_RANGE), (-4, HIST_DEFAULT_RANGE), (65537, HIST_DEFAULT_RANGE),
                      (101, (0, 99)), (16, (10, 9))]:
        with pytest.raises(NativeError) as exc:
            eng.hist_compute(HistMode.SEQUENTIAL, x, bins, rng)
        assert exc.value.status == Status.INVALID_ARGUMENT, (bins, rng)
        r = eng.hist_benchmark(HistMode.OPENMP, x, bins, rng)
        assert r.status == Status.INVALID_ARGUMENT, (bins, rng)
    for bad_mode in (-1, 4, 42):
        assert eng.hist_benchmark(bad_mode, x, 16).status == Status.INVALID_ARGUMENT
    assert eng.hist_benchmark(HistMode.SEQUENTIAL, x, 16, repetitions=0).status == Status.INVALID_ARGUMENT
    for bad_dist in (-1, 4, 99):
        with pytest.raises(NativeError) as exc:
            eng.hist_generate(10, bad_dist)
        assert exc.value.status == Status.INVALID_ARGUMENT
    with pytest.raises(NativeError):
        eng.hist_generate(10, Distribution.UNIFORM, (5, 4))


def test_null_pointers_rejected_natively(eng):
    import ctypes
    from engine.native import PclBenchConfig, PclHistResult, PclHistSpec, _iptr
    lib = eng._lib
    x = eng.hist_generate(10, Distribution.UNIFORM, HIST_DEFAULT_RANGE, SEED)
    spec = PclHistSpec(bins=4, min_value=LO, max_value=HI, reserved=0)
    cfg = PclBenchConfig(repetitions=1, warmup_runs=0, num_threads=0, validate=1)
    res = PclHistResult()
    assert lib.pcl_hist_benchmark(0, None, 10, ctypes.byref(spec), ctypes.byref(cfg), None, None,
                                  ctypes.byref(res)) == Status.INVALID_ARGUMENT
    assert lib.pcl_hist_benchmark(0, _iptr(x), 10, None, ctypes.byref(cfg), None, None,
                                  ctypes.byref(res)) == Status.INVALID_ARGUMENT
    assert lib.pcl_hist_benchmark(0, _iptr(x), 0, ctypes.byref(spec), ctypes.byref(cfg), None, None,
                                  ctypes.byref(res)) == Status.INVALID_ARGUMENT
    assert lib.pcl_hist_compute(0, _iptr(x), 10, ctypes.byref(spec), 0, None, None, None, 0) \
        == Status.INVALID_ARGUMENT
    assert lib.pcl_hist_generate(None, 10, 0, 0, 9, 1) == Status.INVALID_ARGUMENT


def test_incorrect_reference_detected(eng, cuda_available):
    x = eng.hist_generate(10_000, Distribution.SKEWED, HIST_DEFAULT_RANGE, SEED)
    ref, _ = numpy_histogram(x, 64, LO, HI)
    ref[3] += 1   # one element "double counted"
    for mode in _modes(cuda_available):
        r = eng.hist_benchmark(mode, x, 64, repetitions=1, reference=ref)
        assert r.status == Status.VALIDATION_FAILED and r.mismatched_bins == 1, mode.label
        assert r.compute.samples == 1   # timings still reported


# --------------------------------------------------------- runner / metrics
def test_runner_and_metrics(eng, cuda_available):
    exp = run_histogram_experiment(1_000_000, 256, distribution=Distribution.CONCENTRATED,
                                   threads=4, repetitions=3, engine=eng, return_counts=True)
    rows = {r["mode"]: r for r in exp.summary_rows()}
    assert set(rows) == {"sequential", "openmp", "cuda_global_atomic", "cuda_shared"}
    assert rows["sequential"]["speedup"] == pytest.approx(1.0)
    assert rows["openmp"]["efficiency"] == pytest.approx(rows["openmp"]["speedup"] / 4)
    # expected share 0.95 + 0.05/256 ~ 0.9502; allow sampling noise
    assert rows["sequential"]["bins"] == 256 and rows["sequential"]["max_bin_share"] > 0.94
    for r in exp.results:
        if r.ok:
            assert np.array_equal(r.counts, exp.reference)   # every mode, identical counts
    for label in ("cuda_global_atomic", "cuda_shared"):
        row = rows[label]
        if cuda_available:
            assert row["status"] == "OK" and row["valid"] and row["efficiency"] is None
            seq = rows["sequential"]["compute_median_ms"]
            assert row["speedup"] == pytest.approx(seq / row["end_to_end_ms"])   # end-to-end
            assert row["kernel_speedup"] == pytest.approx(seq / row["compute_median_ms"])
        else:
            assert row["status"] == "CUDA_UNAVAILABLE" and row["speedup"] is None
    assert "Melem/s" in metrics.format_table(exp.summary_rows())


def test_runner_cli_histogram():
    proc = subprocess.run([sys.executable, "-m", "engine.runner", "--problem", "histogram",
                           "--lengths", "20000", "--bins", "16,64", "--distribution", "normal,skewed",
                           "--reps", "2"], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("histogram: n=20,000") == 4      # 2 distributions x 2 bin counts


# ------------------------------------------------------- CUDA unavailable
_HIDDEN_GPU_SCRIPT = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from engine.native import load, HistMode, Distribution, NativeError
from engine.runner import run_histogram_experiment
eng = load()
x = eng.hist_generate(5000, Distribution.SKEWED, (0, 9999), 3)
out = {"available": eng.cuda_probe().available}
r = eng.hist_benchmark(HistMode.CUDA_SHARED, x, 64, (0, 9999), repetitions=1)
out["bench_status"] = r.status.name
out["bench_samples"] = r.compute.samples
try:
    eng.hist_compute(HistMode.CUDA_GLOBAL_ATOMIC, x, 64, (0, 9999))
    out["compute"] = "returned counts"
except NativeError as e:
    out["compute"] = e.status.name
exp = run_histogram_experiment(5000, 64, value_range=(0, 9999), repetitions=1, engine=eng)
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
                           "cuda_global_atomic": "CUDA_UNAVAILABLE", "cuda_shared": "CUDA_UNAVAILABLE"}


def test_selftest_exit_code_without_gpu():
    exe = ROOT / "build" / "bin" / "pcl_selftest.exe"
    if not exe.is_file():
        pytest.skip("pcl_selftest.exe not built")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    proc = subprocess.run([str(exe), "--only", "histogram", "--no-bench"], env=env,
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 2, proc.stdout[-2000:]   # CPU tests passed, CUDA not executed
    assert "cuda_global_atomic=N/A" in proc.stdout and "cuda_shared=N/A" in proc.stdout
