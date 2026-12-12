"""live_accept の結果を消す関数（純粋な部分）のテスト。"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ml/nn"))
sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("live_accept", ROOT / "scripts/ml/nn/live_accept.py")
LA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LA)

RACE_HEADER = ["race_id", "syusso_tosu", "nyusen_tosu", "lap_times_sec", "first_3f_sec", "last_3f_sec",
               "tenko_cd", "siba_baba_cd", "dirt_baba_cd", "baba_cd", "toroku_tosu", "data_kubun"]
HORSE_HEADER = ["race_id", "umaban", "result_ijyo_cd"] + LA.EMPTY_HORSE_COLS + LA.ZERO_HORSE_COLS + ["data_kubun"]


def _write(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _read(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_blank_races(tmp_path):
    _write(tmp_path / "r.csv", RACE_HEADER, [
        ["2026120606050201", "16", "16", "12.0;10.7;;;", "34.7", "37.7", "2", "0", "1", "1", "16", "7"],
        ["2026121306050401", "0", "0", ";;;;", "", "", "0", "0", "0", "0", "16", "2"]])
    stats = LA.blank_races_csv(tmp_path / "r.csv", tmp_path / "o.csv", "20261206")
    a, b = _read(tmp_path / "o.csv")
    assert stats["blanked_races"] == 1
    assert (a["data_kubun"], a["syusso_tosu"], a["nyusen_tosu"], a["lap_times_sec"], a["first_3f_sec"],
            a["last_3f_sec"], a["baba_cd"], a["toroku_tosu"]) == ("2", "0", "0", ";;;;", "", "", "0", "16")
    assert b == _read(tmp_path / "r.csv")[1]


def test_blank_horses_keeps_scratches(tmp_path):
    def row(rid, u, ijyo, kubun):
        vals = {c: "5" for c in LA.EMPTY_HORSE_COLS}
        vals.update({c: "1" for c in LA.ZERO_HORSE_COLS})
        return [rid, u, ijyo] + [vals[c] for c in LA.EMPTY_HORSE_COLS + LA.ZERO_HORSE_COLS] + [kubun]
    _write(tmp_path / "h.csv", HORSE_HEADER, [
        row("2026120606050201", "01", "0", "7"), row("2026120606050201", "02", "1", "7"),
        row("2026120606050201", "03", "3", "7"), row("2026120606050201", "04", "4", "7"),
        row("2026120606050201", "05", "5", "7"), row("2026121306050401", "01", "0", "2")])
    stats = LA.blank_race_horses_csv(tmp_path / "h.csv", tmp_path / "o.csv", "20261206")
    out = _read(tmp_path / "o.csv")
    assert stats == {"blanked_rows": 5, "rows": 6}
    assert [r["result_ijyo_cd"] for r in out[:5]] == ["0", "1", "3", "0", "0"]
    for r in out[:5]:
        assert r["data_kubun"] == "2" and r["result_dochaku_kubun"] == "0" and r["result_dochaku_tosu"] == "0"
        assert all(r[c] == "" for c in LA.EMPTY_HORSE_COLS)
    assert out[5] == _read(tmp_path / "h.csv")[5]


def test_make_blank_version_manifest(tmp_path):
    import hashlib
    src = tmp_path / "src"
    src.mkdir()
    _write(src / "races.csv", RACE_HEADER, [["2026120606050201", "16", "16", "1;", "1", "2", "0", "0", "0", "0", "16", "7"]])
    _write(src / "race_horses.csv", HORSE_HEADER, [["2026120606050201", "01", "0"] + ["5"] * 13 + ["1", "1", "7"]])
    (src / "horses.csv").write_text("a\n", encoding="utf-8")
    manifest = {"version_id": "S", "status": "complete", "files": [
        {"name": n, "rows": 1, "bytes": 0, "sha256": ""} for n in ("races.csv", "race_horses.csv", "horses.csv")]}
    (src / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    dst = tmp_path / "S_blank1206"
    LA.make_blank_version(src, dst, "20261206")
    m = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    assert m["version_id"] == "S_blank1206" and m["blank_edit"]["blanked_races"] == 1
    for e in m["files"][:2]:
        assert e["sha256"] == hashlib.sha256((dst / e["name"]).read_bytes()).hexdigest()
    assert json.loads((src / "manifest.json").read_text(encoding="utf-8"))["version_id"] == "S"
