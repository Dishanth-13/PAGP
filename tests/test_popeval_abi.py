"""ABI layout tests for API v6 (Workload 6, Phase 1).

Every public struct (IDs 0-18) is compared field by field between the DLL
(pcl_struct_field_offset: offsetof / sizeof / alignof) and the ctypes
definitions in engine/native.py: struct size, alignment, field count, and
every field's offset, size and kind. The pre-existing structs (IDs 0-9) are
also compared with tests/data/abi_v5_layout.json, generated from the
unmodified v5 build (commit 6dc9ba1) before pcl_api.h was edited, so a
change made consistently on both sides is still detected.

Run:  python -m pytest tests -v
"""
import ctypes
import json
from pathlib import Path

import pytest

from engine import native as nv
from engine.native import (STRUCT_CLASSES, FieldKind, NativeLibraryError, StructId,
                           ctypes_layout, load)

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "data" / "abi_v5_layout.json"
ALL_IDS = list(range(19))


@pytest.fixture(scope="module")
def eng():
    return load()


def test_api_version_is_6(eng):
    assert eng.api_version() == 6 == nv.EXPECTED_API_VERSION
    assert eng.build_info()["api_version"] == 6


def test_every_struct_id_has_ctypes_class():
    assert sorted(int(s) for s in STRUCT_CLASSES) == ALL_IDS
    assert [int(s) for s in StructId] == ALL_IDS


@pytest.mark.parametrize("sid", ALL_IDS)
def test_layout_matches_ctypes(eng, sid):
    cls = STRUCT_CLASSES[StructId(sid)]
    native = eng.native_layout(sid)
    mine = ctypes_layout(cls)
    assert native["size"] == mine["size"] == ctypes.sizeof(cls) == eng._lib.pcl_struct_size(sid)
    assert native["align"] == mine["align"] == ctypes.alignment(cls)
    assert len(native["fields"]) == len(mine["fields"]) == len(cls._fields_)
    for nf, mf in zip(native["fields"], mine["fields"]):
        assert (nf["offset"], nf["size"], nf["kind"]) == (mf["offset"], mf["size"], mf["kind"]), mf["name"]


@pytest.mark.parametrize("sid", ALL_IDS)
def test_fields_are_contiguous(eng, sid):
    """No field is missing on BOTH sides: gaps are only alignment padding."""
    cls = STRUCT_CLASSES[StructId(sid)]
    native = eng.native_layout(sid)
    end = 0
    for (name, ftype), f in zip(cls._fields_, native["fields"]):
        align = ctypes.alignment(ftype)
        assert f["offset"] >= end, name
        assert f["offset"] - end < align, f"{name}: gap of {f['offset'] - end} bytes"
        end = f["offset"] + f["size"]
    assert native["size"] - end < native["align"], "tail padding larger than the alignment"


def test_pointer_fields(eng):
    ptr = ctypes.sizeof(ctypes.c_void_p)
    assert ptr == 8
    tables = eng.native_layout(int(StructId.POPEVAL_TABLES))
    kinds = [f["kind"] for f in tables["fields"]]
    assert kinds == [FieldKind.SCALAR] + [FieldKind.POINTER] * 6
    for f in tables["fields"][1:]:
        assert f["size"] == ptr and f["offset"] % ptr == 0
    # No other struct contains a pointer.
    for sid in ALL_IDS:
        if sid != StructId.POPEVAL_TABLES:
            assert all(f["kind"] != FieldKind.POINTER for f in eng.native_layout(sid)["fields"])


def test_v6_struct_sizes(eng):
    expected = {StructId.POPEVAL_TABLES: 56, StructId.POPEVAL_CONSTANTS: 80,
                StructId.POPEVAL_GENSPEC: 56, StructId.POPEVAL_SPEC: 64,
                StructId.POPEVAL_RESULT: 696, StructId.TIMING_QUARTILES: 32,
                StructId.FIELD_LAYOUT: 40, StructId.BUILD_INFO: 608, StructId.POPEVAL_MEMORY: 112}
    for sid, size in expected.items():
        assert eng.native_layout(int(sid))["size"] == size, sid.name


def test_v5_structs_match_golden_file(eng):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert golden["api_version"] == 5
    assert golden["source_commit"].startswith("6dc9ba1")
    assert [s["id"] for s in golden["structs"]] == list(range(10))
    for g in golden["structs"]:
        sid = g["id"]
        cls = STRUCT_CLASSES[StructId(sid)]
        assert cls.__name__ == g["name"]
        native = eng.native_layout(sid)
        mine = ctypes_layout(cls)
        assert native["size"] == mine["size"] == g["size"], g["name"]
        assert native["align"] == mine["align"] == g["align"], g["name"]
        assert len(native["fields"]) == len(mine["fields"]) == len(g["fields"]), g["name"]
        for gf, nf, mf in zip(g["fields"], native["fields"], mine["fields"]):
            assert mf["name"] == gf["name"]
            assert (gf["offset"], gf["size"], gf["kind"]) == (nf["offset"], nf["size"], nf["kind"])
            assert (gf["offset"], gf["size"], gf["kind"]) == (mf["offset"], mf["size"], mf["kind"])


def test_probe_rejects_bad_ids(eng):
    out = nv.PclFieldLayout()
    assert eng._lib.pcl_struct_field_offset(19, 0, ctypes.byref(out)) == nv.Status.INVALID_ARGUMENT
    assert eng._lib.pcl_struct_field_offset(-1, 0, ctypes.byref(out)) == nv.Status.INVALID_ARGUMENT
    st = eng._lib.pcl_struct_field_offset(0, 6, ctypes.byref(out))
    assert st == nv.Status.INVALID_ARGUMENT
    assert out.struct_size == 32 and out.field_count == 6   # still filled for a known struct
    assert eng._lib.pcl_struct_field_offset(0, 0, None) == nv.Status.INVALID_ARGUMENT


def test_load_time_check_reports_reordered_fields(eng, monkeypatch):
    # Moving the two int32 fields in front of the two 8-byte ones keeps the
    # struct size, so a size-only check would pass; the field-by-field check
    # must fail with a diagnostic naming the field.
    fields = list(nv.PclMcSpec._fields_)       # samples(int64) seed(uint64) block(int32) grid(int32)
    moved = type("PclMcSpec", (ctypes.Structure,),
                 {"_fields_": [fields[2], fields[3], fields[0], fields[1]]})
    assert ctypes.sizeof(moved) == ctypes.sizeof(nv.PclMcSpec)   # size-only check would pass
    monkeypatch.setitem(STRUCT_CLASSES, StructId.MC_SPEC, moved)
    with pytest.raises(NativeLibraryError) as exc:
        eng._check_abi()
    msg = str(exc.value)
    assert "PclMcSpec.cuda_block_size" in msg and "offset" in msg


def test_load_time_check_reports_kind_and_count(eng, monkeypatch):
    fields = list(nv.PclPopEvalTables._fields_)
    as_int = type("PclPopEvalTables", (ctypes.Structure,),
                  {"_fields_": [fields[0], ("cost", ctypes.c_int64)] + fields[2:]})
    monkeypatch.setitem(STRUCT_CLASSES, StructId.POPEVAL_TABLES, as_int)
    with pytest.raises(NativeLibraryError, match=r"PclPopEvalTables\.cost .*kind"):
        eng._check_abi()
    monkeypatch.setitem(STRUCT_CLASSES, StructId.POPEVAL_TABLES, nv.PclPopEvalTables)
    q = list(nv.PclTimingQuartiles._fields_)
    merged = type("PclTimingQuartiles", (ctypes.Structure,),
                  {"_fields_": q[:3] + [("samples_valid", ctypes.c_int64)]})
    assert ctypes.sizeof(merged) == ctypes.sizeof(nv.PclTimingQuartiles)
    monkeypatch.setitem(STRUCT_CLASSES, StructId.TIMING_QUARTILES, merged)
    with pytest.raises(NativeLibraryError, match="5 fields, ctypes 4"):
        eng._check_abi()


def test_build_info(eng):
    b = eng.build_info()
    assert b["cuda_enabled"] and b["cuda_arch"] == 86
    assert b["build_type"] in ("Release", "Debug", "RelWithDebInfo", "MinSizeRel")
    assert str(b["msvc_full_ver"]).startswith("1939")
    assert b["nvcc_version"].startswith("12.")
    assert "sm_86" in b["cuda_flags"]
    assert b["openmp_version"] == eng.openmp_version()
