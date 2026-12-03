"""Workload 6 experiment driver (Phase 6): matrix, persistence, resume, statuses."""
import csv
import json

import numpy as np
import pytest

from engine import popeval_experiments as px
from engine.native import NativeError, PopEvalMode, Status, load


@pytest.fixture(scope="module")
def eng():
    try:
        return load()
    except Exception as exc:  # pragma: no cover - library missing
        pytest.skip(f"native library unavailable: {exc}")


@pytest.fixture(scope="module")
def has_cuda(eng):
    return eng.cuda_probe().available


THREADS = [1, 2, 4, 8, 16]


# ------------------------------------------------------------------ matrix
def test_matrix_counts_match_the_approved_design():
    cfgs = px.matrix(px.GROUPS, threads=THREADS, s5_tile=2)
    counts = {g: sum(c.group == g for c in cfgs) for g in px.GROUPS}
    assert counts == {"E1": 32, "E2": 40, "E3a": 7, "E3b": 5, "E3c": 8, "E4": 4}
    assert len(cfgs) == 96
    assert len({c.config_id for c in cfgs}) == 96
    # 8 cells, never 1e6 x 1024
    assert len(px.CELLS) == 8 and (1_000_000, 1024) not in px.CELLS
    assert all(c.reps == 15 for c in cfgs)


def test_e2_thread_list_removes_duplicates():
    cfgs = px.matrix(["E2"], threads=[1, 2, 4, 4, 2])
    assert len(cfgs) == 2 * 2 * 2 * 3


def test_stages_are_cumulative():
    st = dict(px.stage_specs(4))
    assert st["S0"] == dict(tables=2, gene_bytes=4, layout=1, block_reduce=1, cand_tile=1,
                            final_reduce=1, cuda_block_size=256)
    assert st["S4"] == dict(st["S0"], tables=1, gene_bytes=1, layout=2, block_reduce=2)
    assert st["S5"] == dict(st["S4"], cand_tile=4)
    assert st["S6"] == dict(st["S5"], final_reduce=2)
    # leave-one-out restores exactly one S0 switch
    e3b = px.matrix(["E3b"], s5_tile=4)
    for c in e3b:
        diff = {k for k, v in c.spec_dict.items() if v != st["S5"][k]}
        assert len(diff) == 1


def test_s5_dependent_configs_wait_for_the_tile():
    no_tile = px.matrix(["E3a", "E3b"])
    assert [c.label for c in no_tile] == ["S0", "S1", "S2", "S3", "S4"]
    probes = px.s5_probe_configs(15)
    assert sorted(c.spec_dict["cand_tile"] for c in probes) == [2, 4]
    assert all(c.group == "E3c" and c.spec_dict["cuda_block_size"] == 256 for c in probes)


def test_smoke_matrix_is_exact_and_separate():
    cfgs = px.smoke_matrix([1, 16])
    assert {c.table_kind for c in cfgs} == {"exact"}
    assert {c.reps for c in cfgs} == {3}
    assert {(c.n_items, c.population) for c in cfgs} == set(px.SMOKE_CELLS)
    assert px.default_out_dir(px.Plan("smoke", ["smoke"], 3)).parent.name == "smoke"


def test_matrix_hash_is_stable_and_sensitive():
    a = px.Plan("groups", ["E4"], 15).request()
    b = px.Plan("groups", ["E4"], 14).request()
    assert px.matrix_hash(a) == px.matrix_hash(dict(a))
    assert px.matrix_hash(a) != px.matrix_hash(b)


def test_status_mapping():
    assert px.status_of(Status.OK) == "completed"
    assert px.status_of(Status.VALIDATION_FAILED) == "failed_validation"
    assert px.status_of(Status.CUDA_UNAVAILABLE) == "unavailable"
    assert px.status_of(Status.OPENMP_UNAVAILABLE) == "unavailable"
    assert px.status_of(Status.OUT_OF_MEMORY) == "skipped_resource"
    assert px.status_of(Status.INVALID_ARGUMENT) == "unsupported"
    assert px.status_of(Status.INTERNAL) == "failed_error"


# --------------------------------------------------------------- real runs
def _tiny(has_cuda):
    cell = (3001, 5)
    cfgs = [px._cfg("T", "seq", 0, cell, reps=3),
            px._cfg("T", "omp pop", 1, cell, dict(omp_strategy=1, omp_schedule=1), 2, reps=3),
            px._cfg("T", "omp item", 1, cell, dict(omp_strategy=2, omp_schedule=2), 2, reps=3),
            # does not fit: recorded as skipped_resource, inputs never generated
            px._cfg("T", "too big", 0, (2**31 - 1, 1), reps=3)]
    if has_cuda:
        cfgs += [px._cfg("T", "cuda basic", 2, cell, reps=3),
                 px._cfg("T", "cuda opt", 3, cell, reps=3),
                 # T=8 cannot run 1024-thread blocks: unsupported, never adapted
                 px._cfg("T", "T8 b1024", 3, cell, dict(cand_tile=8, cuda_block_size=1024), reps=3)]
    return px.Plan("custom", ["T"], 3, custom=cfgs)


def test_tiny_run_records_every_outcome(eng, has_cuda, tmp_path):
    plan = _tiny(has_cuda)
    m = px.Driver(eng, plan, tmp_path, log=lambda *_: None).run()
    recs = px.load_records(tmp_path)
    by = {r["label"]: r for r in recs}
    assert len(recs) == len(plan.custom)
    assert m["groups"]["T"]["state"] == "complete" and m["status"] == "complete"
    for label in ("seq", "omp pop", "omp item"):
        r = by[label]
        assert r["status"] == "completed", r["message"]
        assert r["validation"]["valid"] and r["validation"]["validated_runs"] == 3
        assert r["timing"]["compute"]["samples"] == 3
        assert r["timing"]["h2d"] is None and r["timing"]["table_upload_ms"] is None
    assert by["omp pop"]["threads_used"] == 2
    big = by["too big"]
    assert big["status"] == "skipped_resource" and "timing" not in big
    assert big["memory_estimate"]["host_ok"] is False
    if has_cuda:
        b, o = by["cuda basic"], by["cuda opt"]
        for r in (b, o):
            assert r["status"] == "completed", r["message"]
            t = r["timing"]
            assert t["h2d"]["samples"] == 3 and t["d2h"]["samples"] == 3
            assert t["end_to_end"]["median_ms"] >= t["compute"]["median_ms"]
            assert r["resources"]["regs_per_thread"] > 0
        assert b["timing"]["table_upload_ms"] is None        # re-uploaded per run
        assert o["timing"]["table_upload_ms"] > 0            # resident tables
        u = by["T8 b1024"]
        assert u["status"] == "unsupported" and "exceeds" in u["message"]
        assert u["timing"]["compute"] is None
    # provenance
    env = m["environment"]
    assert env["git"]["commit"] and env["build"] and env["cpu"]["logical_cores"] >= 1
    # exports
    rows = list(csv.DictReader(open(tmp_path / "results.csv", encoding="utf-8")))
    assert len(rows) == len(recs)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    srows = {r["label"]: r for r in summary["rows"]["T"]}
    assert srows["omp pop"]["speedup"] > 0
    assert srows["too big"]["speedup"] is None and srows["too big"]["compute_median_ms"] is None


def test_failed_validation_is_never_completed(eng, tmp_path):
    def wrong_reference(*a, **k):
        return eng.popeval_benchmark(*a, **dict(k, reference=k["reference"] * 1.5 + 1.0))

    plan = px.Plan("custom", ["T"], 3, custom=[px._cfg("T", "seq", 0, (2003, 3), reps=3)])
    px.Driver(eng, plan, tmp_path, log=lambda *_: None, bench=wrong_reference).run()
    (r,) = px.load_records(tmp_path)
    assert r["status"] == "failed_validation"
    assert r["validation"]["valid"] is False and r["throughput_mitems"] is None
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["rows"]["T"][0]["speedup"] is None


def test_interrupt_and_resume_without_duplicates(eng, tmp_path):
    cell = (2003, 4)
    cfgs = [px._cfg("T", f"seq {i}", 0, cell, reps=2 + i) for i in range(4)]
    plan = px.Plan("custom", ["T"], 3, custom=cfgs)
    m = px.Driver(eng, plan, tmp_path, log=lambda *_: None, stop_after=2).run()
    assert m["status"] == "incomplete" and len(m["groups"]["T"]["missing"]) == 2
    # simulate a torn trailing line from a crash during a write
    with open(tmp_path / "results.jsonl", "a", encoding="utf-8") as f:
        f.write('{"config_id": "trunc')
    with pytest.raises(FileExistsError):
        px.Driver(eng, plan, tmp_path, log=lambda *_: None).run()
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    plan2 = px.plan_from_request(manifest["request"])
    m2 = px.Driver(eng, plan2, tmp_path, log=lambda *_: None).run(resume=True)
    recs = px.load_records(tmp_path)
    ids = [r["config_id"] for r in recs]
    assert len(ids) == 4 == len(set(ids)) and m2["status"] == "complete"
    assert set(ids) == {c.config_id for c in cfgs}
    # a complete run resumes as a no-op
    px.Driver(eng, plan2, tmp_path, log=lambda *_: None).run(resume=True)
    assert len(px.load_records(tmp_path)) == 4


def test_resume_refused_on_commit_or_build_mismatch(eng, tmp_path):
    plan = px.Plan("custom", ["T"], 2, custom=[px._cfg("T", "seq", 0, (1001, 2), reps=2)])
    px.Driver(eng, plan, tmp_path, log=lambda *_: None, stop_after=0).run()
    path = tmp_path / "manifest.json"
    good = json.loads(path.read_text(encoding="utf-8"))
    for mutate in (lambda m: m["environment"]["git"].__setitem__("commit", "0" * 40),
                   lambda m: m["environment"]["build"].__setitem__("api_version", -1),
                   lambda m: m.__setitem__("matrix_hash", "deadbeef")):
        bad = json.loads(json.dumps(good))
        mutate(bad)
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(px.ResumeRefused):
            px.Driver(eng, px.plan_from_request(bad["request"]), tmp_path,
                      log=lambda *_: None).run(resume=True)
    assert px.load_records(tmp_path) == []


def test_s5_tile_is_decided_from_e3c_and_recorded(eng, tmp_path, monkeypatch):
    """S5 = the lower median compute of E3c (T, block 256), T in {2, 4};
    E3a S5/S6 and E3b are planned only after that (synthetic timings)."""
    calls = []

    def fake_run(_eng, cfg, _inputs, _bench=None):
        calls.append(cfg)
        t = cfg.spec_dict.get("cand_tile", 0)
        med = {2: 3.0, 4: 2.0}.get(t, 5.0)
        return px._finish({"config_id": cfg.config_id, "group": cfg.group, "label": cfg.label,
                           "mode": cfg.mode, "n_items": cfg.n_items, "population": cfg.population,
                           "table_kind": cfg.table_kind, "status": "completed", "started": 0.0,
                           "timing": {"compute": {"median_ms": med}}})

    monkeypatch.setattr(px, "run_config", fake_run)
    plan = px.Plan("groups", ["E3a", "E3b"], 15)
    m = px.Driver(eng, plan, tmp_path, log=lambda *_: None).run()
    assert m["s5_tile"] == 4
    assert {c["tile"] for c in m["s5_evidence"]["candidates"]} == {2, 4}
    labels = [c.label for c in calls]
    assert labels[:5] == ["S0", "S1", "S2", "S3", "S4"]
    assert "S5 (T=4)" in labels and "S6 (T=4)" in labels
    assert sum(l.startswith("S5 (T=4) without") for l in labels) == 5
    assert m["groups"]["E3a"]["state"] == "complete" and m["groups"]["E3b"]["state"] == "complete"
    assert m["status"] == "complete"


def test_dry_run_prints_matrix_without_running(eng, capsys):
    out = px.dry_run(eng, px.Plan("groups", ["E4"], 15), log=print)
    assert out["counts"] == {"E4": 4}
    assert "rough time" in capsys.readouterr().out


def test_cli_export_csv(eng, tmp_path):
    plan = px.Plan("custom", ["T"], 2, custom=[px._cfg("T", "seq", 0, (1001, 2), reps=2)])
    px.Driver(eng, plan, tmp_path, log=lambda *_: None).run()
    (tmp_path / "results.csv").unlink()
    assert px.main(["--export-csv", str(tmp_path)]) == 0
    assert (tmp_path / "results.csv").is_file()
