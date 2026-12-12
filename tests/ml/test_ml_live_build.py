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
    # どの行にも無い組だけ（結果のある行に当たった R2/01 は入らない）。馬番 00 の行は当たりに数えない
    assert st["not_found"] == [["R9", "05"]]
    st = LB.rewrite_race_horses(src, tmp_path / "c.csv", [("R1", "00", "1")])
    assert st["not_found"] == [["R1", "00"]]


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
            "scratches_fetched": True, "race_fetched_at": "2026-12-12T19:50:00+09:00",
            "fetched_at": "2026-12-12T20:00:00+09:00"}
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
    _build(tmp_path, "20261212T050000Z", race_fetched_at="2026-12-12T17:59:00+09:00")   # 前日 18:00 より前
    # 取消を取った時刻（fetched_at）が 18:00 より後でも、出馬表を取り始めたのが前なら使わない
    _build(tmp_path, "20261212T040000Z", race_fetched_at="2026-12-12T17:55:00+09:00",
           fetched_at="2026-12-13T08:00:00+09:00")
    noracetime = _build(tmp_path, "20261212T030000Z", fetched_at="2026-12-13T08:00:00+09:00")
    (noracetime / "build.json").write_text(json.dumps(
        {k: v for k, v in json.loads((noracetime / "build.json").read_text(encoding="utf-8")).items()
         if k != "race_fetched_at"}), encoding="utf-8")                          # race_fetched_at の無い古い build
    assert LB.find_reusable(tmp_path, day, True) == ok
    newer = _build(tmp_path, "20261212T120000Z", race_fetched_at="2026-12-13T07:00:00+09:00")
    assert LB.find_reusable(tmp_path, day, True) == newer
    assert LB.find_reusable(tmp_path, day, False) == tmp_path / "20261212T080000Z"
    assert LB.find_reusable(tmp_path / "none", day, True) is None
    # 18:00 ちょうどは「より後」ではない
    only = tmp_path / "x"
    _build(only, "20261212T130000Z", race_fetched_at="2026-12-12T18:00:00+09:00")
    assert LB.find_reusable(only, day, True) is None


def test_build_reuse_false_ignores_reusable_build(tmp_path, monkeypatch):
    # nn_picks --rebuild は reuse=False で呼ぶ。再利用できる build があっても新しく作ること（レビュー I-1）
    ok = _build(tmp_path, "20261212T110000Z")
    monkeypatch.setattr(LB, "BUILDS", tmp_path)
    made = []

    class FakeBuilder:
        def __init__(self, day, *, dedupe, race_version, training_version):
            made.append((day, dedupe, race_version))

        def execute(self):
            return tmp_path / "new"
    monkeypatch.setattr(LB, "Builder", FakeBuilder)
    assert LB.build("2026-12-13", dedupe=True, reuse=True) == ok and made == []
    assert LB.build("2026-12-13", dedupe=True, reuse=False) == tmp_path / "new"
    assert made == [(date(2026, 12, 13), True, None)]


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


# ---------------------------------------------------------------------------
# Builder._scratches_and_copy（JV-Link は呼ばない。fetch_scratches は差し替える）
# ---------------------------------------------------------------------------
def _builder_with_fetch_version(tmp_path, monkeypatch):
    fetch_root, race_dir = tmp_path / "fetch", tmp_path / "race"
    src = fetch_root / "versions" / "20261212T000000Z"
    src.mkdir(parents=True)
    _write(src / "race_horses.csv", [["R1", "01", "a", "0", "2"],      # 出馬表（取消が付く）
                                     ["R1", "02", "b", "0", "7"],      # 結果のある行
                                     ["R1", "03", "c", "0", "2"]])
    (src / "races.csv").write_text("race_id\nR1\n", encoding="utf-8")
    man = {"version_id": src.name, "status": "complete", "record_counts": {"SE": 3},
           "files": [{"name": "races.csv", "rows": 1, "bytes": 1, "sha256": "x"},
                     {"name": "race_horses.csv", "rows": 3, "bytes": 1, "sha256": "x"}]}
    (src / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    (race_dir / "versions").mkdir(parents=True)
    monkeypatch.setattr(LB, "RACE_FETCH", fetch_root)
    monkeypatch.setattr(LB, "RACE_DIR", race_dir)
    b = LB.Builder(date(2026, 12, 13), dedupe=True, race_version=None, training_version=None)
    b.dir = tmp_path / "build"
    b.dir.mkdir()
    b.ctx["race_fetch_version"] = src.name
    b.ctx["race_version"] = src.name + "_live"
    return b, race_dir / "versions" / b.ctx["race_version"]


def test_scratches_and_copy_writes_code_and_bookkeeping(tmp_path, monkeypatch):
    import pandas as pd
    import keiba.ingest.scratches as S
    seen = []

    def fake(day):
        seen.append(day)
        return pd.DataFrame({"race_id": ["R1", "R1", "R9"], "umaban": ["01", "02", "05"],
                             "ijyo_cd": ["1", "3", "2"]})
    monkeypatch.setattr(S, "fetch_scratches", fake)
    b, dst = _builder_with_fetch_version(tmp_path, monkeypatch)
    b._scratches_and_copy()
    rows = _read(dst / "race_horses.csv")
    assert rows[1][:2] == ["R1", "01"] and rows[1][3] == "1"      # 出馬表の行に書いた
    assert rows[2][:2] == ["R1", "02"] and rows[2][3] == "0"      # 結果のある行は触らない
    assert seen == ["20261213"]
    assert b.meta["scratches_fetched"] is True
    assert b.meta["scratches_count"] == 1
    assert len(b.meta["scratches_unmatched"]) == 2                 # (R1,02) と (R9,05)
    assert ["R9", "05"] in b.meta["scratches_unmatched"]
    assert b.meta["scratches_not_found"] == [["R9", "05"]]
    assert "scratches_error" not in b.meta
    b.save()
    saved = json.loads((b.dir / "build.json").read_text(encoding="utf-8"))
    assert saved["scratches_fetched"] is True and saved["scratches_count"] == 1


def test_scratches_fetch_failure_continues_with_flag(tmp_path, monkeypatch):
    import keiba.ingest.scratches as S

    def boom(day):
        raise RuntimeError("JV-Link が応答しない")
    monkeypatch.setattr(S, "fetch_scratches", boom)
    b, dst = _builder_with_fetch_version(tmp_path, monkeypatch)
    b._scratches_and_copy()                                         # 例外にならない
    assert b.meta["scratches_fetched"] is False
    assert "RuntimeError" in b.meta["scratches_error"] and "応答しない" in b.meta["scratches_error"]
    assert b.meta["scratches_count"] == 0 and b.meta["scratches_unmatched"] == []
    assert _read(dst / "race_horses.csv")[1][3] == "0"              # 取消は書かない
    # 取消を取れなかったことだけが理由で再利用されないことを、完成した build.json を書いて確かめる
    b.meta.update(status="complete", race_fetched_at="2026-12-13T07:00:00+09:00")
    b.save()
    assert json.loads((b.dir / "build.json").read_text(encoding="utf-8"))["scratches_fetched"] is False
    assert LB.find_reusable(tmp_path, date(2026, 12, 13), True) is None
    b.meta["scratches_fetched"] = True                                 # 対照: 取れていれば再利用される
    b.save()
    assert LB.find_reusable(tmp_path, date(2026, 12, 13), True) == b.dir


def test_pinned_build_json_has_explicit_null_scratches(tmp_path, monkeypatch):
    race_dir, train_dir = tmp_path / "race", tmp_path / "train"
    for root, ver in ((race_dir, "RV"), (train_dir, "TV")):
        (root / "versions" / ver).mkdir(parents=True)
        (root / "versions" / ver / "manifest.json").write_text(
            json.dumps({"fetched_at": "2026-12-12T12:00:00+09:00"}), encoding="utf-8")
    monkeypatch.setattr(LB, "RACE_DIR", race_dir)
    monkeypatch.setattr(LB, "TRAINING_DIR", train_dir)
    b = LB.Builder(date(2026, 12, 13), dedupe=True, race_version="RV", training_version="TV")
    b.dir = tmp_path / "build"
    b.dir.mkdir()
    monkeypatch.setattr(b, "run", lambda spec: "")
    monkeypatch.setattr(b, "_verify", lambda: None)
    monkeypatch.setattr(b, "guard", lambda stage: None)
    b._execute()
    saved = json.loads((b.dir / "build.json").read_text(encoding="utf-8"))
    for key in ("scratches_fetched", "scratches_count", "scratches_unmatched", "scratches_not_found"):
        assert key in saved and saved[key] is None
    assert saved["status"] == "complete"


@pytest.mark.parametrize("dedupe, want", [(True, "1"), (False, "0")])
def test_run_sets_training_dedupe_env_for_every_stage(tmp_path, monkeypatch, dedupe, want):
    # load_workouts の既定（未設定 = 除かない）に頼らず、どの段にも build の dedupe を明示する
    import subprocess
    seen = []

    def fake_run(cmd, cwd, env, stdout, stderr):
        seen.append(env.get("KEIBA_TRAINING_DEDUPE"))
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(LB.subprocess, "run", fake_run)
    monkeypatch.setenv("KEIBA_TRAINING_DEDUPE", "0" if dedupe else "1")    # 親の環境は上書きされる
    b = LB.Builder(date(2026, 12, 13), dedupe=dedupe, race_version=None, training_version=None)
    b.dir = tmp_path / "build"
    b.dir.mkdir()
    monkeypatch.setattr(b, "guard", lambda stage: None)
    for spec in LB.stage_commands({**b.ctx, "build_dir": b.dir}):
        if spec["cmd"][0] != "(in-process)":
            b.run(spec)
    assert seen and set(seen) == {want}


def test_execute_marks_failed_and_reraises_keyboard_interrupt(tmp_path, monkeypatch):
    b = LB.Builder(date(2026, 12, 13), dedupe=True, race_version=None, training_version=None)
    b.dir = tmp_path / "build"

    def interrupt():
        raise KeyboardInterrupt
    monkeypatch.setattr(b, "_execute", interrupt)
    with pytest.raises(KeyboardInterrupt):
        b.execute()
    saved = json.loads((b.dir / "build.json").read_text(encoding="utf-8"))
    assert saved["status"] == "failed" and "KeyboardInterrupt" in saved["error"]


def test_unpinned_execute_records_race_fetched_at_before_fetch(tmp_path, monkeypatch):
    # 再利用の判定に使う race_fetched_at は、出馬表を取る段より前に書く（取消を取った fetched_at とは別）
    monkeypatch.setattr(LB, "RAW_ROOT", tmp_path / "raw")
    (tmp_path / "raw").mkdir()
    day = date(2000, 1, 2)          # 前日 18:00 は必ず過去なので、時計に依らず再利用の対象になる
    b = LB.Builder(day, dedupe=True, race_version=None, training_version=None)
    b.dir = tmp_path / "build"
    b.dir.mkdir()
    seen = {}

    def run(spec):
        if spec["name"] == "fetch_race":
            seen["race_fetched_at"] = b.meta.get("race_fetched_at")
        if spec["name"] in ("dump_slop", "dump_wood"):
            (tmp_path / "raw" / f"x_{spec['name'][5:].upper()}").mkdir()
        return "version_id: V1\n"

    def scratches():
        b.meta["scratches_fetched"] = True
        b.meta["fetched_at"] = "2099-01-01T00:00:00+09:00"
    monkeypatch.setattr(b, "run", run)
    monkeypatch.setattr(b, "_scratches_and_copy", scratches)
    monkeypatch.setattr(b, "_verify", lambda: None)
    monkeypatch.setattr(b, "guard", lambda stage: None)
    b._execute()
    saved = json.loads((b.dir / "build.json").read_text(encoding="utf-8"))
    assert seen["race_fetched_at"] is not None and saved["race_fetched_at"] == seen["race_fetched_at"]
    assert saved["race_fetched_at"] < saved["fetched_at"]
    assert LB.find_reusable(tmp_path, day, True) == b.dir
