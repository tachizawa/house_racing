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


def _report_case(monkeypatch, eh_b, picks_b="01-02-03"):
    import pandas as pd
    summ = {"a": pd.DataFrame({"eh_n": [2.0], "tier": ["★"], "picks": ["01-02-03"]}, index=["R1"]),
            "b": pd.DataFrame({"eh_n": [eh_b], "tier": ["★"], "picks": [picks_b]}, index=["R1"])}
    monkeypatch.setattr(LA, "_summ", lambda rows, ps, model: summ[rows])
    monkeypatch.setattr(LA, "_keyed", lambda rows, ps: [pd.Series([0.5], index=["R1_01"]) if rows == "a"
                                                          else pd.Series([0.5 + (eh_b - 2.0)], index=["R1_01"])])
    return {"seeds": [0], "t_main": 1.8, "t_sub": 2.0}


def test_report_numeric_gate(monkeypatch):
    model = _report_case(monkeypatch, 2.0 + 1e-5)
    assert LA._report("a", "a", None, "b", "b", None, model)["pass"] is False                 # CPU 同士は数値も見る
    r = LA._report("a", "a", None, "b", "b", None, model, tol=LA.VS_FWD_TOL)
    assert r["pass"] is True and r["eh_n_max_abs_diff"] > 1e-6                               # GPU/CPU の差は通す
    model = _report_case(monkeypatch, 2.0 + 5e-3)
    assert LA._report("a", "a", None, "b", "b", None, model, tol=LA.VS_FWD_TOL)["pass"] is False    # 大きな差は拾う
    model = _report_case(monkeypatch, 2.0 + 1e-5, picks_b="01-02-04")
    assert LA._report("a", "a", None, "b", "b", None, model, tol=LA.VS_FWD_TOL)["pass"] is False    # 上位3頭は合否


def test_report_no_common_races_fails(monkeypatch):
    import pandas as pd
    monkeypatch.setattr(LA, "_summ", lambda rows, ps, model: pd.DataFrame(
        {"eh_n": [2.0], "tier": [""], "picks": ["x"]}, index=["R1" if rows == "a" else "R2"]))
    monkeypatch.setattr(LA, "_keyed", lambda rows, ps: [pd.Series(dtype=float)])
    r = LA._report("a", "a", None, "b", "b", None, {"seeds": [0], "t_main": 1.8, "t_sub": 2.0}, tol=LA.VS_FWD_TOL)
    assert r["pass"] is False                                                                 # 落ちずに不合格


def test_vs_fwd_uses_loose_tolerance():
    import inspect
    src = inspect.getsource(LA.cmd_vs_fwd)
    assert "tol=VS_FWD_TOL" in src
    assert LA.CPU_TOL < 1.5e-4 < LA.VS_FWD_TOL      # gpu_ref_maxdiff（最大 1.5e-4）は vs-fwd でだけ通す
