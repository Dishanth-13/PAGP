"""Workload 6: spec / input validation, backend availability, the memory
estimate and resource checks, and the native test programs.

pcl_popeval_compute / _benchmark run every check first; an execution mode
that is not implemented yet then reports "not implemented yet". A call that
passed every check therefore either runs (OK) or reports "not implemented
yet" - see accepted(). These tests pin the checks and their order.

Run:  python -m pytest tests -v
"""
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from engine import native as nv
from engine.native import (NativeError, PopEvalMode, PopEvalValueKind, Status, load, popeval_spec)

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "bin"
SEED = 20251201
# Execution modes implemented so far.
IMPLEMENTED = set(PopEvalMode)


def accepted(mode, st, msg):
    """The call passed every check: it ran, or the mode is not implemented yet."""
    if mode in IMPLEMENTED:
        return st == Status.OK
    return st == Status.INVALID_ARGUMENT and "not implemented yet" in msg


@pytest.fixture(scope="module")
def eng():
    return load()


@pytest.fixture(scope="module")
def cuda_available(eng):
    return eng.cuda_probe().available


@pytest.fixture(scope="module")
def data(eng):
    t = eng.popeval_generate_tables(1000, SEED, value_kind=PopEvalValueKind.EXACT)
    g = eng.popeval_generate_population(t, 4, seed=3)
    return t, g


def _status(eng, mode, t, g, spec):
    try:
        eng.popeval_compute(mode, t, g, spec)
    except NativeError as exc:
        return exc.status, str(exc)
    return Status.OK, ""


def test_modes_validate_then_run(eng, data, cuda_available):
    t, g = data
    for mode in PopEvalMode:
        st, msg = _status(eng, mode, t, g, popeval_spec(4))
        if mode.is_cuda and not cuda_available:
            assert st == Status.CUDA_UNAVAILABLE
            continue
        assert accepted(mode, st, msg), (mode, st, msg)
        r = eng.popeval_benchmark(mode, t, g, repetitions=3, warmup_runs=1)
        assert r.status == st and r.host_bytes > 0 and r.resolved["population"] == 4
        assert r.compute.samples == (3 if mode in IMPLEMENTED else 0)


def test_empty_population(eng, data, cuda_available):
    """D7: P = 0 validates the arguments and the backend, then returns OK with no samples."""
    t, _ = data
    empty = np.empty((0, t.n_items), dtype=np.uint8)
    for mode in PopEvalMode:
        r = eng.popeval_benchmark(mode, t, empty, popeval_spec(0))
        if mode.is_cuda and not cuda_available:
            assert r.status == Status.CUDA_UNAVAILABLE
            continue
        assert r.status == Status.OK and r.compute.samples == 0 and r.end_to_end.samples == 0
        assert eng.popeval_compute(mode, t, empty, popeval_spec(0)).shape == (0, 11)
    # Invalid arguments are still rejected with P = 0.
    r = eng.popeval_benchmark(PopEvalMode.SEQUENTIAL, t, empty, popeval_spec(0, cuda_block_size=64))
    assert r.status == Status.INVALID_ARGUMENT
    bad = eng.popeval_generate_tables(1000, SEED, value_kind=PopEvalValueKind.EXACT)
    bad.cost[0, 0] = np.nan
    assert eng.popeval_benchmark(PopEvalMode.SEQUENTIAL, bad, empty, popeval_spec(0)).status ==         Status.INVALID_ARGUMENT


def test_resolved_defaults(eng, data, cuda_available):
    t, _ = data
    empty = np.empty((0, t.n_items), dtype=np.uint8)
    r = eng.popeval_benchmark(PopEvalMode.OPENMP, t, empty, popeval_spec(0))
    assert r.resolved["omp_strategy"] == 1 and r.resolved["omp_schedule"] == 1
    r = eng.popeval_benchmark(PopEvalMode.OPENMP, t, empty, popeval_spec(0, omp_strategy=2, omp_schedule=2))
    assert r.resolved["omp_strategy"] == 2 and r.resolved["omp_schedule"] == 2
    if not cuda_available:
        pytest.skip("CUDA not available")
    s0 = eng.popeval_benchmark(PopEvalMode.CUDA_BASIC, t, empty, popeval_spec(0)).resolved
    assert (s0["cuda_block_size"], s0["gene_bytes"], s0["tables"], s0["cand_tile"], s0["layout"],
            s0["block_reduce"], s0["final_reduce"]) == (256, 4, 2, 1, 1, 1, 1)
    assert s0["grid_items"] == 4        # ceil(1000 / 256), below the 4 * SM cap
    s3 = eng.popeval_benchmark(PopEvalMode.CUDA_OPTIMIZED, t, empty, popeval_spec(0)).resolved
    assert (s3["gene_bytes"], s3["tables"], s3["cand_tile"], s3["layout"], s3["block_reduce"],
            s3["final_reduce"]) == (1, 1, 2, 2, 2, 1)


SPEC_REJECTIONS = [
    (PopEvalMode.SEQUENTIAL, dict(omp_strategy=1)),
    (PopEvalMode.SEQUENTIAL, dict(gene_bytes=1)),
    (PopEvalMode.OPENMP, dict(omp_strategy=3)),
    (PopEvalMode.OPENMP, dict(omp_schedule=-1)),
    (PopEvalMode.OPENMP, dict(cuda_block_size=128)),
    (PopEvalMode.SEQUENTIAL, dict(exact_validation=2)),
    (PopEvalMode.CUDA_BASIC, dict(omp_strategy=1)),
    (PopEvalMode.CUDA_BASIC, dict(gene_bytes=1)),
    (PopEvalMode.CUDA_BASIC, dict(tables=1)),
    (PopEvalMode.CUDA_BASIC, dict(cand_tile=2)),
    (PopEvalMode.CUDA_BASIC, dict(layout=2)),
    (PopEvalMode.CUDA_BASIC, dict(block_reduce=2)),
    (PopEvalMode.CUDA_BASIC, dict(final_reduce=2)),
    (PopEvalMode.CUDA_OPTIMIZED, dict(cuda_block_size=48)),
    (PopEvalMode.CUDA_OPTIMIZED, dict(cuda_block_size=2048)),
    (PopEvalMode.CUDA_OPTIMIZED, dict(cand_tile=3)),
    (PopEvalMode.CUDA_OPTIMIZED, dict(gene_bytes=2)),
    (PopEvalMode.CUDA_OPTIMIZED, dict(grid_items=-1)),
]


@pytest.mark.parametrize("mode,fields", SPEC_REJECTIONS)
def test_spec_rejections(eng, data, cuda_available, mode, fields):
    if mode.is_cuda and not cuda_available:
        pytest.skip("CUDA not available (backend check comes first)")
    t, g = data
    st, msg = _status(eng, mode, t, g, popeval_spec(4, **fields))
    assert st == Status.INVALID_ARGUMENT and "not implemented" not in msg, msg


def test_spec_accepts_explicit_s0_values_and_non_power_of_two_blocks(eng, data, cuda_available):
    if not cuda_available:
        pytest.skip("CUDA not available")
    t, g = data
    s0 = dict(gene_bytes=4, tables=2, cand_tile=1, layout=1, block_reduce=1, final_reduce=1)
    st, msg = _status(eng, PopEvalMode.CUDA_BASIC, t, g, popeval_spec(4, **s0))
    assert accepted(PopEvalMode.CUDA_BASIC, st, msg), msg
    for b in (32, 96, 160):
        st, msg = _status(eng, PopEvalMode.CUDA_OPTIMIZED, t, g, popeval_spec(4, cuda_block_size=b))
        assert accepted(PopEvalMode.CUDA_OPTIMIZED, st, msg), (b, msg)
    st, msg = _status(eng, PopEvalMode.CUDA_OPTIMIZED, t, g, popeval_spec(4, cuda_block_size=1024, cand_tile=1))
    assert accepted(PopEvalMode.CUDA_OPTIMIZED, st, msg), msg
    # The default tile (T = 2) needs more registers than 1024 threads allow:
    # rejected with a diagnostic, the block size is never changed.
    st, msg = _status(eng, PopEvalMode.CUDA_OPTIMIZED, t, g, popeval_spec(4, cuda_block_size=1024))
    assert st == Status.INVALID_ARGUMENT and "exceeds" in msg and "registers" in msg, msg


def test_reserved_and_population_limits(eng, data):
    t, g = data
    s = popeval_spec(4)
    s.reserved[3] = 1
    assert _status(eng, PopEvalMode.SEQUENTIAL, t, g, s)[0] == Status.INVALID_ARGUMENT
    big = np.zeros((1, 1000), dtype=np.uint8)
    view = t.view()
    out = np.empty(11)
    msg = ctypes.create_string_buffer(256)
    for P in (-1, 65536):
        spec = popeval_spec(0)
        spec.population = P
        st = eng._lib.pcl_popeval_compute(0, ctypes.byref(view), big.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                                          ctypes.byref(spec), 0, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                          msg, 256)
        assert st == Status.INVALID_ARGUMENT and b"population" in msg.value


def test_exact_validation_requires_qualifying_tables(eng, data):
    t, g = data
    st, msg = _status(eng, PopEvalMode.SEQUENTIAL, t, g, popeval_spec(4, exact_validation=1))
    assert accepted(PopEvalMode.SEQUENTIAL, st, msg), msg      # exact tables qualify
    real = eng.popeval_generate_tables(1000, SEED, value_kind=PopEvalValueKind.REALISTIC)
    st, msg = _status(eng, PopEvalMode.SEQUENTIAL, real, g, popeval_spec(4, exact_validation=1))
    assert st == Status.INVALID_ARGUMENT and "integer" in msg
    # Integer-valued, but the STORAGE terms sum beyond 2^53.
    huge = eng.popeval_generate_tables(1000, SEED, value_kind=PopEvalValueKind.EXACT)
    huge.cost[:] = 2.0 ** 52
    st, msg = _status(eng, PopEvalMode.SEQUENTIAL, huge, g, popeval_spec(4, exact_validation=1))
    assert st == Status.INVALID_ARGUMENT and "2^53" in msg and "STORAGE" in msg


# ------------------------------------------------------------ memory estimate
def test_memory_estimate_formulas(eng, cuda_available):
    m = eng.popeval_memory_estimate(PopEvalMode.SEQUENTIAL, 100, popeval_spec(7))
    assert (m["host_tables"], m["host_genes"], m["host_reference"], m["host_output"], m["host_temp"]) \
        == (6800, 700, 2 * 88 * 7, 88 * 7, 0)
    assert m["host_total"] == 6800 + 700 + 1232 + 616 and m["dev_total"] == 0
    assert m["dev_available"] == -1 and m["device_ok"] and m["host_ok"] and m["host_available"] > 0
    m = eng.popeval_memory_estimate(PopEvalMode.SEQUENTIAL, 100, popeval_spec(7), include_caller_buffers=False)
    assert m["host_tables"] == 0 and m["host_genes"] == 0
    m = eng.popeval_memory_estimate(PopEvalMode.OPENMP, 100, popeval_spec(7, omp_strategy=2), threads=6)
    assert m["host_temp"] == 88 * 6 * 7
    m = eng.popeval_memory_estimate(PopEvalMode.OPENMP, 100, popeval_spec(7, omp_strategy=1), threads=6)
    assert m["host_temp"] == 0
    if not cuda_available:
        with pytest.raises(NativeError) as exc:
            eng.popeval_memory_estimate(PopEvalMode.CUDA_BASIC, 100, popeval_spec(7))
        assert exc.value.status == Status.CUDA_UNAVAILABLE
        return
    m = eng.popeval_memory_estimate(PopEvalMode.CUDA_BASIC, 100, popeval_spec(7, grid_items=10))
    assert (m["host_temp"], m["dev_tables"], m["dev_genes"], m["dev_partials"], m["dev_output"]) == \
        (4 * 700 + 72 * 100, 72 * 100, 4 * 700, 88 * 10 * 7, 88 * 7)   # temp: int32 genes + AoS staging
    m = eng.popeval_memory_estimate(PopEvalMode.CUDA_OPTIMIZED, 100,
                                    popeval_spec(7, grid_items=10, cand_tile=4, layout=2))
    assert (m["dev_tables"], m["dev_genes"], m["dev_partials"], m["host_temp"]) == \
        (68 * 100, 700, 88 * 10 * 2 * 4, 0)      # ceil(7/4) * 4 candidate slots
    m = eng.popeval_memory_estimate(PopEvalMode.CUDA_OPTIMIZED, 100, popeval_spec(7, final_reduce=2))
    assert m["dev_partials"] == 0
    assert m["dev_available"] > 0 and m["device_ok"]


def test_memory_estimate_caps(eng):
    with pytest.raises(NativeError) as exc:
        eng.popeval_memory_estimate(PopEvalMode.SEQUENTIAL, 2 ** 20, popeval_spec(65535))
    assert exc.value.status == Status.INVALID_ARGUMENT              # P * N > 2^31 - 1
    for n in (0, 2 ** 31):
        with pytest.raises(NativeError):
            eng.popeval_memory_estimate(PopEvalMode.SEQUENTIAL, n, popeval_spec(1))
    # Largest allowed problem: computed without overflow, never resized.
    m = eng.popeval_memory_estimate(PopEvalMode.SEQUENTIAL, 32767, popeval_spec(65535))
    assert m["host_genes"] == 32767 * 65535


def test_matrix_worst_cell_estimate(eng, cuda_available):
    """Worst cell of the approved matrix (N = 10^6, P = 256, mode 2 / S0)."""
    if not cuda_available:
        pytest.skip("CUDA not available")
    m = eng.popeval_memory_estimate(PopEvalMode.CUDA_BASIC, 10 ** 6, popeval_spec(256))
    assert m["host_genes"] == 256 * 10 ** 6 and m["host_temp"] == 4 * 256 * 10 ** 6 + 72 * 10 ** 6
    assert m["dev_genes"] == 4 * 256 * 10 ** 6 and m["dev_tables"] == 72 * 10 ** 6


def test_resource_check_rejects_before_touching_genes(eng, cuda_available):
    """The host/device check runs before any gene is read and never shrinks the
    problem: 65535 x 32767 int32 genes (8.6 GB) cannot fit, so the call returns
    OUT_OF_MEMORY even though only a 1-candidate gene buffer exists."""
    if not cuda_available:
        pytest.skip("CUDA not available")
    t = eng.popeval_generate_tables(32767, SEED, value_kind=PopEvalValueKind.EXACT)
    view = t.view()
    tiny = np.zeros(32767, dtype=np.uint8)
    spec = popeval_spec(65535, gene_bytes=4)
    res = nv.PclPopEvalResult()
    cfg = nv.PclBenchConfig(repetitions=1, warmup_runs=0, num_threads=0, validate=0)
    eng._lib.pcl_popeval_benchmark(3, ctypes.byref(view), tiny.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                                   ctypes.byref(spec), ctypes.byref(cfg), None, None, ctypes.byref(res))
    assert res.status == Status.OUT_OF_MEMORY, res.message
    msg = res.message.decode()
    assert "not enough" in msg and "needs" in msg      # host (or device) limit, with byte counts
    assert res.population == 65535 and res.compute.samples == 0


# ------------------------------------------------------ native test programs
def test_native_unittest():
    exe = BIN / "pcl_unittest.exe"
    if not exe.is_file():
        pytest.skip("pcl_unittest.exe not built")
    proc = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout
    assert "0 failure(s)" in proc.stdout


def test_native_selftest_popeval(cuda_available):
    exe = BIN / "pcl_selftest.exe"
    if not exe.is_file():
        pytest.skip("pcl_selftest.exe not built")
    proc = subprocess.run([str(exe), "--only", "popeval"], capture_output=True, text=True, timeout=600)
    assert proc.returncode == (0 if cuda_available else 2), proc.stdout[-3000:]
    assert "[FAIL]" not in proc.stdout and "Workload 6" in proc.stdout


def test_without_gpu(tmp_path):
    """CUDA hidden: CUDA modes report CUDA_UNAVAILABLE (never a CPU fallback),
    CPU modes are unaffected, and the self-test exits with 2 and no failures."""
    script = r"""
import json, numpy as np
from engine.native import load, PopEvalMode, PopEvalValueKind, popeval_spec, NativeError
e = load()
t = e.popeval_generate_tables(100, 1, value_kind=PopEvalValueKind.EXACT)
g = e.popeval_generate_population(t, 2)
out = {"available": e.cuda_probe().available}
for m in PopEvalMode:
    out[m.label] = e.popeval_benchmark(m, t, g).status.name
    out[m.label + "_empty"] = e.popeval_benchmark(m, t, g[:0], popeval_spec(0)).status.name
try:
    e.popeval_memory_estimate(PopEvalMode.CUDA_BASIC, 100, popeval_spec(2))
    out["estimate"] = "OK"
except NativeError as exc:
    out["estimate"] = exc.status.name
print(json.dumps(out))
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["available"] is False
    assert out["cuda_basic"] == out["cuda_optimized"] == "CUDA_UNAVAILABLE"
    assert out["cuda_basic_empty"] == out["cuda_optimized_empty"] == "CUDA_UNAVAILABLE"
    for m in (PopEvalMode.SEQUENTIAL, PopEvalMode.OPENMP):           # CPU modes unaffected
        assert out[m.label] == ("OK" if m in IMPLEMENTED else "INVALID_ARGUMENT"), m
    assert out["sequential_empty"] == out["openmp_empty"] == "OK"
    assert out["estimate"] == "CUDA_UNAVAILABLE"
    exe = BIN / "pcl_selftest.exe"
    if exe.is_file():
        proc = subprocess.run([str(exe), "--only", "popeval"], env=env, capture_output=True, text=True,
                              timeout=600)
        assert proc.returncode == 2 and "[FAIL]" not in proc.stdout, proc.stdout[-3000:]
