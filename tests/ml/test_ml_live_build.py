"""scripts/ml/nn/live_build.py の純粋な部分。JV-Link・data/ は使わない。"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("live_build", ROOT / "scripts/ml/nn/live_build.py")
LB = importlib.util.module_from_spec(_spec)
sys.modules["live_build"] = LB
_spec.loader.exec_module(LB)

HEADER = ["race_id", "umaban", "bamei", "result_ijyo_cd", "data_kubun"]


def _write(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(rows)


def _read(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def test_rewrite_removes_00_and_applies_scratches(tmp_path):
    src, dst = tmp_path / "a.csv", tmp_path / "b.csv"
    _write(src, [["R1", "01", "あ,い", "0", "1"], ["R1", "00", "x", "0", "1"],
                 ["R1", "02", "u", "0", "2"], ["R2", "01", "v", "0", "7"],   # 結果のある行
                 ["R3", "01", "w", "0", "1"]])
    st = LB.rewrite_race_horses(src, dst, [("R1", "01", "1"), ("R1", "02", "3"),
                                           ("R2", "01", "1"), ("R9", "05", "1")])
    rows = _read(dst)
    assert rows[0] == HEADER
    assert [r[:2] for r in rows[1:]] == [["R1", "01"], ["R1", "02"], ["R2", "01"], ["R3", "01"]]
    assert rows[1][2] == "あ,い" and rows[1][3] == "1" and rows[2][3] == "3"
    assert rows[3][3] == "0"              # 結果のある行には触らない
    assert rows[4][3] == "0"              # "0" は空にならない
    assert st["removed_umaban00"] == 1 and st["applied"] == 2 and st["rows"] == 4
    assert st["unmatched"] == [["R2", "01"], ["R9", "05"]]


def test_rewrite_missing_column(tmp_path):
    src = tmp_path / "a.csv"
    src.write_text("race_id,umaban\nR,01\n", encoding="utf-8")
    with pytest.raises(LB.BuildError):
        LB.rewrite_race_horses(src, tmp_path / "b.csv", [])


def test_copy_live_version_updates_manifest(tmp_path):
    src = tmp_path / "v" / "20261201T000000Z"
    src.mkdir(parents=True)
    _write(src / "race_horses.csv", [["R1", "00", "x", "0", "1"], ["R1", "01", "a", "0", "1"]])
    (src / "races.csv").write_text("race_id\nR1\n", encoding="utf-8")
    man = {"version_id": src.name, "status": "complete", "record_counts": {"RA": 1, "SE": 2},
           "files": [{"name": "races.csv", "rows": 1, "bytes": 1, "sha256": "x"},
                     {"name": "race_horses.csv", "rows": 2, "bytes": 1, "sha256": "x"}]}
    (src / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    dst = tmp_path / "out" / (src.name + "_live")
    dst.parent.mkdir()
    LB.copy_live_version(src, dst, [("R1", "01", "1")])
    m = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    assert m["version_id"] == dst.name and m["record_counts"]["SE"] == 1
    ent = {e["name"]: e for e in m["files"]}["race_horses.csv"]
    assert ent["rows"] == 1 and ent["sha256"] == LB._sha256(dst / "race_horses.csv")
    assert m["live_edit"]["removed_umaban00"] == 1 and m["live_edit"]["scratches_applied"] == 1
    assert (dst / "races.csv").read_bytes() == (src / "races.csv").read_bytes()
    assert _read(src / "race_horses.csv")[1][1] == "00"     # 元は変えない
    with pytest.raises(LB.BuildError):
        LB.copy_live_version(src, dst, [])
    assert not list(dst.parent.glob("*.partial"))


def _build(root: Path, name: str, **meta):
    d = root / name
    d.mkdir(parents=True)
    base = {"status": "complete", "date": "2026-12-13", "dedupe": True, "pinned": False,
            "scratches_fetched": True, "fetched_at": "2026-12-12T20:00:00+09:00"}
    (d / "build.json").write_text(json.dumps({**base, **meta}), encoding="utf-8")
    return d


def test_find_reusable_rules(tmp_path):
    day = date(2026, 12, 13)
    ok = _build(tmp_path, "20261212T110000Z")
    _build(tmp_path, "20261212T100000Z", status="failed")
    _build(tmp_path, "20261212T090000Z", date="2026-12-14")
    _build(tmp_path, "20261212T080000Z", dedupe=False)
    _build(tmp_path, "20261212T070000Z", pinned=True)
    _build(tmp_path, "20261212T060000Z", scratches_fetched=False)
    _build(tmp_path, "20261212T050000Z", fetched_at="2026-12-12T17:59:00+09:00")   # 前日 18:00 より前
    assert LB.find_reusable(tmp_path, day, True) == ok
    newer = _build(tmp_path, "20261212T120000Z", fetched_at="2026-12-13T07:00:00+09:00")
    assert LB.find_reusable(tmp_path, day, True) == newer
    assert LB.find_reusable(tmp_path, day, False) == tmp_path / "20261212T080000Z"
    assert LB.find_reusable(tmp_path / "none", day, True) is None
    # 18:00 ちょうどは「より後」ではない
    only = tmp_path / "x"
    _build(only, "20261212T130000Z", fetched_at="2026-12-12T18:00:00+09:00")
    assert LB.find_reusable(only, day, True) is None


def test_select_prune_and_prune_scope(tmp_path):
    names = ["20261201T000000Z", "20261202T000000Z_nodedupe", "20261203T000000Z", "20261204T000000Z",
             "other", "20261205T000000Z"]
    assert LB.select_prune(names) == ["20261202T000000Z_nodedupe", "20261201T000000Z"]
    builds = tmp_path / "builds"
    for n in names:
        (builds / n).mkdir(parents=True)
    outside = tmp_path / "20260101T000000Z"
    outside.mkdir()
    assert LB.prune(builds) == ["20261202T000000Z_nodedupe", "20261201T000000Z"]
    assert (builds / "other").exists() and outside.exists() and (builds / "20261205T000000Z").exists()
    with pytest.raises(LB.BuildError):
        LB.prune(tmp_path)          # builds という名前でないものは拒否
