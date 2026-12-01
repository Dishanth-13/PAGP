"""Python-side tests of Monte Carlo pi estimation (Phase 5).

Complements core/tools/selftest_monte_carlo.cpp. The key independent check is
a pure NumPy re-implementation of the documented generator (SplitMix64 on
uint64 with wrap-around arithmetic + the integer circle test): every native
mode must reproduce its count EXACTLY. The CUDA-unavailable path is checked in
a subprocess with the GPU hidden.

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
from engine.native import MC_MAX_SAMPLES, McMode, NativeError, Status, load
from engine.runner import run_monte_carlo_experiment

ROOT = Path(__file__).resolve().parent.parent
SEED = 20251201


@pytest.fixture(scope="module")
def eng():
    return load()


@pytest.fixture(scope="module")
def cuda_available(eng):
    return eng.cuda_probe().available


def _modes(cuda_available):
    return list(McMode) if cuda_available else [McMode.SEQUENTIAL, McMode.OPENMP]


# ---------------------------------------------- independent NumPy generator
_M = np.uint64(0xFFFFFFFFFFFFFFFF)


def _mix(x: np.ndarray) -> np.ndarray:
    """SplitMix64 finaliser on uint64 arrays (NumPy wraps modulo 2^64)."""
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def numpy_inside(seed: int, start: int, stop: int):
    """x, y, inside for samples [start, stop) - written from the documentation."""
    s0 = _mix(np.array([seed], dtype=np.uint64))[0]
    i = np.arange(start, stop, dtype=np.uint64)
    x = _mix(s0 ^ (np.uint64(2) * i)) >> np.uint64(33)
    y = _mix(s0 ^ (np.uint64(2) * i + np.uint64(1))) >> np.uint64(33)
    with np.errstate(over="ignore"):
        inside = (x * x + y * y) <= np.uint64(1 << 62)    # < 2^63: no wrap-around
    return x, y, inside


def numpy_count(seed: int, n: int, chunk: int = 4_000_000) -> int:
    total = 0
    for start in range(0, n, chunk):
        total += int(numpy_inside(seed, start, min(n, start + chunk))[2].sum())
    return total


# ---------------------------------------------------------------- generator
@pytest.mark.parametrize("seed", [0, 1, 42, 2**64 - 1, SEED])
def test_native_generator_matches_numpy(eng, seed):
    idx = [0, 1, 2, 3, 999, 123_456_789, 2**40 + 3, MC_MAX_SAMPLES - 1]
    for i in idx:
        x, y, inside = eng.mc_sample(seed, i)
        nx, ny, nin = numpy_inside(seed, i, i + 1)
        assert (x, y, inside) == (int(nx[0]), int(ny[0]), bool(nin[0])), (seed, i)
        assert 0 <= x < 2**31 and 0 <= y < 2**31
        assert inside == (x * x + y * y <= 2**62)          # Python big ints: exact


def test_generator_rejects_bad_index(eng):
    for bad in (-1, MC_MAX_SAMPLES):
        with pytest.raises(NativeError):
            eng.mc_sample(1, bad)


# ------------------------------------------------------------- correctness
@pytest.mark.parametrize("n", [1, 2, 3, 7, 31, 32, 33, 1000, 1023, 4097, 100_003, 1_000_000])
@pytest.mark.parametrize("seed", [0, 7, SEED])
def test_all_modes_match_numpy(eng, cuda_available, n, seed):
    expected = numpy_count(seed, n)
    for mode in _modes(cuda_available):
        assert eng.mc_compute(mode, n, seed, threads=4) == expected, (mode.label, n, seed)


def test_large_counts_match_numpy(eng, cuda_available):
    n = 20_000_003
    expected = numpy_count(SEED, n)
    for mode in _modes(cuda_available):
        assert eng.mc_compute(mode, n, SEED) == expected, mode.label


def test_hundred_million_identical_across_modes(eng, cuda_available):
    counts = {m.label: eng.mc_compute(m, 100_000_000, SEED) for m in _modes(cuda_available)}
    assert len(set(counts.values())) == 1, counts


def test_reproducible_and_seed_sensitive(eng, cuda_available):
    for mode in _modes(cuda_available):
        a = eng.mc_compute(mode, 1_000_000, 1)
        assert a == eng.mc_compute(mode, 1_000_000, 1)
        assert a != eng.mc_compute(mode, 1_000_000, 2)


@pytest.mark.parametrize("threads", [1, 2, 3, 5, 7, 8, 13, 16])
def test_openmp_thread_counts(eng, threads):
    n = 3_000_017
    expected = numpy_count(SEED, n)
    r = eng.mc_benchmark(McMode.OPENMP, n, SEED, repetitions=1, threads=threads,
                         reference_inside=expected)
    assert r.ok and r.valid and r.threads_used == threads and r.inside == expected


@pytest.mark.parametrize("block", [32, 96, 256, 1024])
@pytest.mark.parametrize("grid", [1, 3, 160, 5000])
def test_cuda_launch_configurations(eng, cuda_available, block, grid):
    if not cuda_available:
        pytest.skip("CUDA unavailable")
    n = 1_000_003
    r = eng.mc_benchmark(McMode.CUDA, n, SEED, repetitions=1, cuda_block_size=block,
                         cuda_grid_size=grid, reference_inside=numpy_count(SEED, n))
    assert r.ok and r.valid, r.message
    assert r.block_size == block
    assert r.grid_size == min(grid, math.ceil(n / block))   # never more blocks than needed


# ------------------------------------------------------------- statistics
def test_estimate_statistics(eng):
    for n in (10_000_000, 100_000_000):
        r = eng.mc_benchmark(McMode.OPENMP, n, SEED, repetitions=1, validate=False)
        p = math.pi / 4
        assert r.std_error == pytest.approx(4 * math.sqrt(p * (1 - p) / n))
        assert r.pi_estimate == pytest.approx(4 * r.inside / n)
        assert r.abs_error == pytest.approx(abs(r.pi_estimate - math.pi))
        assert r.abs_error < 5 * r.std_error                # 5-sigma sanity bound
    one = eng.mc_benchmark(McMode.SEQUENTIAL, 1, SEED, repetitions=1)
    assert one.ok and one.inside in (0, 1) and one.pi_estimate in (0.0, 4.0)


def test_statistics_identical_across_modes(eng, cuda_available):
    rs = [eng.mc_benchmark(m, 2_000_000, 5, repetitions=1) for m in _modes(cuda_available)]
    assert all(r.ok for r in rs)
    assert len({(r.inside, r.pi_estimate, r.abs_error, r.std_error) for r in rs}) == 1


# ----------------------------------------------------------------- timings
def test_cpu_timing_fields(eng):
    r = eng.mc_benchmark(McMode.SEQUENTIAL, 2_000_000, SEED, repetitions=4, warmup_runs=1)
    assert r.ok and r.valid and r.threads_used == 1 and r.compute.samples == 4
    assert r.end_to_end.median_ms == r.compute.median_ms
    assert r.h2d.samples == 0 and r.d2h.samples == 0
    assert r.throughput_msamples == pytest.approx(2_000_000 / (r.compute.median_ms * 1e-3) / 1e6)


def test_cuda_timing_fields(eng, cuda_available):
    if not cuda_available:
        pytest.skip("CUDA unavailable")
    info = eng.cuda_probe()
    r = eng.mc_benchmark(McMode.CUDA, 50_000_000, SEED, repetitions=3, warmup_runs=2)
    assert r.ok and r.valid, r.message
    assert r.compute.samples == r.d2h.samples == r.end_to_end.samples == 3
    assert r.h2d.samples == 0                      # no input transfer exists
    assert r.end_to_end.median_ms >= r.compute.median_ms > 0
    assert r.block_size == 256 and r.grid_size == info.multiprocessors * 8
    assert r.threads_used == 0


# ------------------------------------------------------------------ errors
def test_invalid_arguments(eng):
    for bad_n in (0, -1, MC_MAX_SAMPLES + 1):
        with pytest.raises(NativeError) as exc:
            eng.mc_compute(McMode.SEQUENTIAL, bad_n, 1)
        assert exc.value.status == Status.INVALID_ARGUMENT
        assert eng.mc_benchmark(McMode.OPENMP, bad_n, 1).status == Status.INVALID_ARGUMENT
    for bad_mode in (-1, 3, 4, 42):
        r = eng.mc_benchmark(bad_mode, 1000, 1)
        assert r.status == Status.INVALID_ARGUMENT, bad_mode
    assert "single CUDA implementation" in eng.mc_benchmark(3, 1000, 1).message
    for block in (16, 33, 2048):
        assert eng.mc_benchmark(McMode.CUDA, 1000, 1, cuda_block_size=block).status == Status.INVALID_ARGUMENT
    assert eng.mc_benchmark(McMode.CUDA, 1000, 1, cuda_grid_size=-1).status == Status.INVALID_ARGUMENT
    assert eng.mc_benchmark(McMode.SEQUENTIAL, 1000, 1, repetitions=0).status == Status.INVALID_ARGUMENT
    assert eng.mc_benchmark(McMode.SEQUENTIAL, 1000, 1, warmup_runs=-1).status == Status.INVALID_ARGUMENT


def test_null_pointers_rejected_natively(eng):
    import ctypes
    from engine.native import PclBenchConfig, PclMcResult, PclMcSpec
    lib = eng._lib
    spec = PclMcSpec(samples=1000, seed=1, cuda_block_size=0, cuda_grid_size=0)
    cfg = PclBenchConfig(repetitions=1, warmup_runs=0, num_threads=0, validate=1)
    res = PclMcResult()
    out = ctypes.c_int64()
    assert lib.pcl_mc_benchmark(0, None, ctypes.byref(cfg), None, ctypes.byref(res)) == Status.INVALID_ARGUMENT
    assert lib.pcl_mc_benchmark(0, ctypes.byref(spec), None, None, ctypes.byref(res)) == Status.INVALID_ARGUMENT
    assert lib.pcl_mc_benchmark(0, ctypes.byref(spec), ctypes.byref(cfg), None, None) == Status.INVALID_ARGUMENT
    assert lib.pcl_mc_compute(0, None, 0, ctypes.byref(out), None, 0) == Status.INVALID_ARGUMENT
    assert lib.pcl_mc_compute(0, ctypes.byref(spec), 0, None, None, 0) == Status.INVALID_ARGUMENT
    assert lib.pcl_mc_sample(1, 0, None, None, None) == Status.OK     # outputs are optional


def test_incorrect_reference_detected(eng, cuda_available):
    wrong = numpy_count(3, 10_000) + 1
    for mode in _modes(cuda_available):
        r = eng.mc_benchmark(mode, 10_000, 3, repetitions=1, reference_inside=wrong)
        assert r.status == Status.VALIDATION_FAILED and not r.valid, mode.label
        assert r.compute.samples == 1          # timings still reported


# --------------------------------------------------------- runner / metrics
def test_runner_and_metrics(eng, cuda_available):
    exp = run_monte_carlo_experiment(4_000_000, seed=11, threads=4, repetitions=2, engine=eng)
    assert exp.reference_inside == numpy_count(11, 4_000_000)
    rows = {r["mode"]: r for r in exp.summary_rows()}
    assert set(rows) == {"sequential", "openmp", "cuda"}
    assert rows["sequential"]["speedup"] == pytest.approx(1.0)
    assert rows["openmp"]["efficiency"] == pytest.approx(rows["openmp"]["speedup"] / 4)
    assert rows["sequential"]["pi_estimate"] == pytest.approx(exp.pi_estimate)
    if cuda_available:
        cuda = rows["cuda"]
        assert cuda["status"] == "OK" and cuda["valid"] and cuda["efficiency"] is None
        assert cuda["h2d_ms"] is None                         # absent, not "0 ms"
        assert cuda["inside"] == exp.reference_inside
        seq = rows["sequential"]["compute_median_ms"]
        assert cuda["speedup"] == pytest.approx(seq / cuda["end_to_end_ms"])
    else:
        assert rows["cuda"]["status"] == "CUDA_UNAVAILABLE" and rows["cuda"]["speedup"] is None
    assert "Melem/s" in metrics.format_table(exp.summary_rows())


def test_runner_cli_monte_carlo():
    proc = subprocess.run([sys.executable, "-m", "engine.runner", "--problem", "monte_carlo",
                           "--samples", "1000,100003", "--seed", "9", "--reps", "2", "--warmup", "0",
                           "--threads", "3"], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("Monte Carlo pi: n=") == 2
    assert proc.stdout.count("identical inside count in every executed mode: yes") == 2


# ------------------------------------------------------- CUDA unavailable
_HIDDEN_GPU_SCRIPT = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from engine.native import load, McMode, NativeError
from engine.runner import run_monte_carlo_experiment
eng = load()
out = {"available": eng.cuda_probe().available}
r = eng.mc_benchmark(McMode.CUDA, 100000, 3, repetitions=1)
out["bench_status"] = r.status.name
out["bench_samples"] = r.compute.samples
try:
    eng.mc_compute(McMode.CUDA, 100000, 3)
    out["compute"] = "returned a count"
except NativeError as e:
    out["compute"] = e.status.name
exp = run_monte_carlo_experiment(100000, seed=3, repetitions=1, engine=eng)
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
    assert out["rows"] == {"sequential": "OK", "openmp": "OK", "cuda": "CUDA_UNAVAILABLE"}


def test_selftest_exit_code_without_gpu():
    exe = ROOT / "build" / "bin" / "pcl_selftest.exe"
    if not exe.is_file():
        pytest.skip("pcl_selftest.exe not built")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    proc = subprocess.run([str(exe), "--only", "monte_carlo", "--no-bench"], env=env,
                          capture_output=True, text=True, timeout=900)
    assert proc.returncode == 2, proc.stdout[-2000:]
    assert "cuda=N/A" in proc.stdout
