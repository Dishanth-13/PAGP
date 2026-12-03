"""Workload 6 in the Python engine (Phase 7): runner, metrics, metadata, driver."""
import json

import pytest

from engine import metrics, popeval as meta
from engine import runner
from engine.native import PopEvalMode, Status, load


@pytest.fixture(scope="module")
def eng():
    try:
        return load()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"native library unavailable: {exc}")


@pytest.fixture(scope="module")
def has_cuda(eng):
    return eng.cuda_probe().available


@pytest.fixture(scope="module")
def default_exp(eng):
    return runner.run_popeval_experiment(20_011, 16, repetitions=8, threads=2, engine=eng)


def test_metadata_is_complete_and_serialisable():
    json.dumps(meta.WORKLOAD)
    assert [m["label"] for m in meta.WORKLOAD["modes"]] == [m.label for m in PopEvalMode]
    assert set(meta.WORKLOAD["options"]) == {"openmp", "cuda_basic", "cuda_optimized"}
    assert "throughput_mitems" in meta.WORKLOAD["metrics"]


def test_options_reach_only_their_mode():
    opts = dict(omp_strategy=2, cand_tile=4, cuda_block_size=128, layout=1, grid_items=0)
    assert meta.mode_spec_fields(0, opts) == {}
    assert meta.mode_spec_fields(1, opts) == {"omp_strategy": 2}
    assert meta.mode_spec_fields(2, opts) == {"cuda_block_size": 128}
    assert meta.mode_spec_fields(3, opts) == {"cand_tile": 4, "cuda_block_size": 128, "layout": 1}


def test_all_modes_through_the_runner(default_exp, has_cuda):
    exp = default_exp
    assert [r.mode for r in exp.results] == list(PopEvalMode)
    by = {r.mode: r for r in exp.results}
    for mode in (PopEvalMode.SEQUENTIAL, PopEvalMode.OPENMP):
        assert by[mode].ok and by[mode].valid and by[mode].validated_runs == 8
    assert by[PopEvalMode.OPENMP].threads_used == 2
    for mode in (PopEvalMode.CUDA_BASIC, PopEvalMode.CUDA_OPTIMIZED):
        r = by[mode]
        if has_cuda:
            assert r.ok and r.valid, r.message
        else:   # never replaced by a CPU run
            assert r.status == Status.CUDA_UNAVAILABLE and r.compute.samples == 0
    for label in ("sequential", "openmp"):
        assert exp.memory[label]["host_ok"]


def test_summary_rows_are_real_and_distinct(default_exp, has_cuda):
    rows = {r["mode"]: r for r in default_exp.summary_rows()}
    seq, omp = rows["sequential"], rows["openmp"]
    assert seq["speedup"] == pytest.approx(1.0)
    assert omp["efficiency"] == pytest.approx(omp["speedup"] / 2)
    assert seq["throughput_mitems"] == pytest.approx(16 * 20_011 / seq["compute_median_ms"] / 1e3, rel=1e-6)
    for r in (seq, omp):
        assert r["h2d_ms"] is None and r["transfer_overhead"] is None and r["regs_per_thread"] is None
        assert r["max_error_ratio"] is not None and r["max_error_ratio"] <= 1.0
    if has_cuda:
        basic, opt = rows["cuda_basic"], rows["cuda_optimized"]
        for r in (basic, opt):
            assert r["end_to_end_ms"] > r["compute_median_ms"] > 0
            assert r["h2d_ms"] > 0 and r["d2h_ms"] > 0
            assert r["transfer_overhead"] == pytest.approx(1 - r["compute_median_ms"] / r["end_to_end_ms"])
            assert r["kernel_speedup"] > r["speedup"]
            assert r["regs_per_thread"] > 0 and r["local_bytes"] == 0
            assert r["device_bytes"] > 0 and r["block_size"] == 256
        assert basic["table_upload_ms"] is None      # S0 re-uploads per run (inside H2D)
        assert opt["table_upload_ms"] > 0            # resident tables, uploaded once
    text = metrics.format_table(list(rows.values()))
    assert "Mitem/s" in text
    json.dumps(default_exp.to_dict())


def test_exact_tables_and_cuda_switches(eng, has_cuda):
    if not has_cuda:
        pytest.skip("no CUDA device")
    exp = runner.run_popeval_experiment(
        4099, 7, modes=[PopEvalMode.SEQUENTIAL, PopEvalMode.CUDA_OPTIMIZED], table_kind="exact",
        repetitions=3, engine=eng,
        options=dict(cand_tile=4, layout=1, gene_bytes=4, tables=2, block_reduce=1, final_reduce=2,
                     cuda_block_size=128))
    seq, opt = exp.results
    assert seq.exact and opt.exact and opt.ok, opt.message
    assert opt.resolved["cand_tile"] == 4 and opt.resolved["final_reduce"] == 2
    assert opt.block_size == 128
    row = exp.summary_rows()[1]
    assert row["table_upload_ms"] is None        # tables=2: re-uploaded each run


def test_unsupported_block_is_reported_not_adapted(eng, has_cuda):
    if not has_cuda:
        pytest.skip("no CUDA device")
    exp = runner.run_popeval_experiment(
        5000, 8, modes=[PopEvalMode.CUDA_OPTIMIZED], repetitions=3, engine=eng,
        options=dict(cand_tile=8, cuda_block_size=1024))
    (r,) = exp.results
    assert r.status == Status.INVALID_ARGUMENT and "exceeds" in r.message
    (row,) = exp.summary_rows()
    assert row["compute_median_ms"] is None and row["speedup"] is None
    assert row["throughput_mitems"] is None


def test_resource_check_runs_before_inputs(eng):
    """N = 2^31-1 with P = 1 does not fit: reported, never generated or shrunk."""
    exp = runner.run_popeval_experiment(2**31 - 1, 1, modes=[PopEvalMode.SEQUENTIAL], repetitions=1,
                                        engine=eng)
    (r,) = exp.results
    assert r.status == Status.OUT_OF_MEMORY and r.n_items == 2**31 - 1
    assert "memory estimate" in r.message and r.compute.samples == 0
    assert exp.memory["sequential"]["host_ok"] is False
    (row,) = exp.summary_rows()
    assert row["status"] == "OUT_OF_MEMORY" and row["speedup"] is None and row["host_bytes"] is None


def test_invalid_runner_arguments(eng):
    with pytest.raises(ValueError):
        runner.run_popeval_experiment(100, 2, options={"bogus": 1}, engine=eng)
    with pytest.raises(ValueError):
        runner.run_popeval_experiment(100, 2, table_kind="other", engine=eng)
    with pytest.raises(ValueError):
        runner.run_popeval_driver(["E9"], engine=eng, dry_run=True)


def test_cli_popeval_cpu_modes(capsys):
    rc = runner.main(["--problem", "popeval", "--items", "3001", "--population", "4", "--reps", "3",
                      "--modes", "openmp", "--omp-strategy", "2", "--omp-schedule", "2"])
    out = capsys.readouterr().out
    assert rc == 0 and "sequential" in out and "openmp" in out and "Mitem/s" in out


def test_driver_dry_run_through_engine(eng):
    res = runner.run_popeval_driver(["E3c", "E4"], dry_run=True, engine=eng, log=lambda *_: None)
    assert res["dry_run"]["counts"] == {"E3c": 8, "E4": 4}


def test_driver_group_through_engine(eng, has_cuda, tmp_path):
    """E4 (4 configurations, N1e5/P1024) through the engine with 3 reps."""
    if not has_cuda:
        pytest.skip("no CUDA device")
    res = runner.run_popeval_driver(["E4"], out_dir=tmp_path, reps=3, engine=eng, log=lambda *_: None)
    m, s = res["manifest"], res["summary"]
    assert m["groups"]["E4"]["state"] == "complete"
    rows = s["rows"]["E4"]
    assert [r["block_size"] for r in rows] == [64, 128, 256, 512]
    assert all(r["status"] == "completed" and r["valid"] for r in rows)
    assert all(r["end_to_end_median_ms"] > r["compute_median_ms"] for r in rows)
