"""scripts/ml/nn/live_lib.py の純粋な関数。data/ は読まない。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")   # select_rule → nnlib が torch を読む

ROOT = Path(__file__).resolve().parents[2]
_DIR = ROOT / "scripts/ml/nn"
sys.path.insert(0, str(_DIR))
_spec = importlib.util.spec_from_file_location("live_lib", _DIR / "live_lib.py")
LL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LL)


def _rows(spec):
    """spec: (race_id, date, has_result) を1レース2頭で。"""
    recs = []
    for rid, d, hr in spec:
        for u in ("01", "02"):
            recs.append({"race_id": rid, "race_date": pd.Timestamp(d), "umaban": u, "has_result": hr})
    return pd.DataFrame(recs)


def _render_base(**kw):
    base = {"status": "ok", "date": "2026-12-13", "created_at": "x", "fetched_at": "2026-12-12 10:00",
            "model_id": "m1", "t_main": 1.78, "t_sub": 2.1, "versions": {"race": "v1"}, "sanity": {},
            "races_total": 3, "races_target": 3, "races_with_result": 0, "races_not_final": 0,
            "scratch_verified": True, "scratches_count": 0, "picks": []}
    base.update(kw)
    return base


def test_preday_drop_matches_ps1():
    ps1 = (ROOT / "scripts/ml/nn/wf_chain_preday.ps1").read_text(encoding="utf-8")
    assert all(p in ps1 for p in LL.PREDAY_DROP) and len(LL.PREDAY_DROP) > 0
    drop = [l for l in ps1.splitlines() if l.startswith("$drop")][0].split('"')[1].split(",")
    assert drop == LL.PREDAY_DROP


def test_target_mask_mixed_day():
    rows = _rows([("R1", "2026-12-13", True), ("R2", "2026-12-13", False), ("R3", "2026-12-14", False)])
    m, info = LL.target_mask(rows, "2026-12-13")
    assert set(rows.loc[m, "race_id"]) == {"R2"}
    assert info == {"races_total": 2, "races_target": 1, "races_with_result": 1, "races_not_final": 0}


def test_target_mask_not_final():
    rows = _rows([("R2", "2026-12-13", False)])
    m, info = LL.target_mask(rows, "2026-12-13", races_on_day=3)
    assert info["races_not_final"] == 2 and info["races_target"] == 1 and m.sum() == 2


def test_all_done_mask():
    rows = _rows([("R1", "2026-12-13", True), ("R2", "2026-12-13", True), ("R3", "2026-12-14", False)])
    assert set(rows.loc[LL.all_done_mask(rows, "2026-12-13"), "race_id"]) == {"R1", "R2"}
    rows2 = _rows([("R1", "2026-12-13", True), ("R2", "2026-12-13", False)])
    assert not LL.all_done_mask(rows2, "2026-12-13").any()


def test_suspicious_missing():
    feats = pd.DataFrame({"a": [np.nan, np.nan, 1.0, 2.0], "b": [np.nan, np.nan, np.nan, np.nan]})
    tgt = np.array([True, True, False, False]); ref = ~tgt
    assert LL.suspicious_missing(feats, tgt, ref, ["a", "b"]) == ["a"]


def test_match_rate_threshold():
    ref = pd.Series([2.0, 1.9, 1.5, 1.0]); cand = pd.Series([3.0, 2.5, 2.4, 0.1])
    assert LL.match_rate_threshold(ref, 1.8, cand) == 2.5    # ref で2件 → cand の2番目


def test_match_rate_threshold_ties_and_empty():
    cand = pd.Series([3.0, 2.5, 2.5, 0.1])
    # 2件目の値 2.5 は3件目と同値: 閾値 2.5 なら組ごと（3件）選ぶ
    t = LL.match_rate_threshold(pd.Series([2.0, 1.9, 1.0]), 1.8, cand)
    assert t == 2.5 and (cand >= t).sum() == 3
    assert LL.match_rate_threshold(pd.Series([1.0]), 1.8, cand) == float("inf")


def _scored(ps_vals):
    """ps_vals: {race: [score,...]} → rows と ps（種1本）。"""
    recs, sc = [], []
    for rid, vals in ps_vals.items():
        for i, v in enumerate(vals, 1):
            recs.append({"race_id": rid, "race_date": pd.Timestamp("2026-12-13"),
                         "umaban": f"{i:02d}", "target_top3": 0})
            sc.append(v)
    rows = pd.DataFrame(recs)
    return rows, [pd.Series(sc, index=rows.index)]


def test_pick_races_tiers():
    # 点数差が大きいレースほど上位3頭に確率が集まり eh_n が大きい
    rows, ps = _scored({"A": [6, 6, 6, -6, -6, -6, -6, -6], "B": [1, 1, 1, 0, 0, 0, 0, 0],
                        "C": [0, 0, 0, 0, 0, 0, 0, 0]})
    out = LL.pick_races(ps, rows, t_main=1.5, t_sub=2.5, rank_by="z")
    eh = out["eh_n"]
    assert eh["A"] > 2.5 > eh["B"] >= 1.5 > eh["C"]
    assert out["tier"].to_dict() == {"A": "★★", "B": "★", "C": ""}
    assert all(len(p) == 3 for p in out["picks_qn"])
    assert np.isclose([sum(p) for p in out["picks_qn"]], eh.to_numpy()).all()


def test_render_not_final():
    assert "出馬表が未確定" in LL.render(_render_base(status="not_final"))


def test_render_no_picks():
    assert "該当なし" in LL.render(_render_base())


def test_render_no_races():
    assert "開催なし" in LL.render(_render_base(status="no_races"))


def test_render_picks_and_notes():
    pk = [{"race_id": "R", "jyo": "06", "race_num": 11, "race_name": "テスト杯", "kyori_m": 1600,
           "track_kind": "芝", "field_size": 16, "eh_n": 2.3, "tier": "★★",
           "horses": [{"umaban": "03", "bamei": "アルファ", "qn": 0.9}, {"umaban": "07", "bamei": "ベータ", "qn": 0.8},
                      {"umaban": "01", "bamei": "ガンマ", "qn": 0.6}]}]
    s = LL.render(_render_base(picks=pk, scratch_verified=False, races_with_result=2))
    assert "中山11R" in s and "アルファ" in s and "★★" in s
    assert "取消は 2026-12-10 10:00".replace("12-10", "12-12") in s
    assert "取消の反映は未確認" in s and "対象外" in s
    assert "取消の反映は未確認" not in LL.render(_render_base(picks=pk))


# ---- モデルの採用・戻し ----
DEFAULT = {"id": "ftp_final", "t_main": 1.7937591075897217, "t_sub": 1.95, "note": "x"}


def _write_model(root, mid, note=""):
    p = root / "models" / mid / "model.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(__import__("json").dumps({"id": mid, "note": note}), encoding="utf-8")


def test_active_defaults_to_ftp_final(tmp_path):
    m = LL.active_model(tmp_path, default=DEFAULT)
    assert m["id"] == "ftp_final" and m["t_main"] == pytest.approx(1.7937591075897217)
    assert (tmp_path / "active.json").exists()


def test_adopt_and_rollback(tmp_path):
    LL.active_model(tmp_path, default=DEFAULT)
    _write_model(tmp_path, "cand1")
    LL.adopt(tmp_path, "cand1", reason="test")
    assert LL.active_model(tmp_path)["id"] == "cand1"
    assert LL.rollback(tmp_path) == "ftp_final"
    assert LL.active_model(tmp_path)["id"] == "ftp_final"
    assert len((tmp_path / "history.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_adopt_unknown_and_smoke(tmp_path):
    LL.active_model(tmp_path, default=DEFAULT)
    with pytest.raises(ValueError):
        LL.adopt(tmp_path, "nope", reason="x")
    _write_model(tmp_path, "sm", note="smoke test")
    with pytest.raises(ValueError):
        LL.adopt(tmp_path, "sm", reason="x")
    LL.adopt(tmp_path, "sm", reason="x", force=True)
    assert LL.active_model(tmp_path)["id"] == "sm"


def test_rollback_without_history(tmp_path):
    LL.active_model(tmp_path, default=DEFAULT)
    with pytest.raises(ValueError):
        LL.rollback(tmp_path)


def _load_lp():
    spec = importlib.util.spec_from_file_location("live_predict", _DIR / "live_predict.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _result(day, created):
    return {"status": "ok", "date": day, "created_at": created, "fetched_at": "x", "model_id": "ftp_final",
            "t_main": 1.79, "t_sub": 1.96, "versions": {}, "races_total": 0, "races_target": 0,
            "races_with_result": 0, "picks": []}


def test_no_races_day():
    LP = _load_lp()
    res = LP.result_for_empty_day("2026-12-15", model={"id": "ftp_final", "t_main": 1.79, "t_sub": 1.96},
                                  fetched_at="2026-12-14T12:00:00+09:00")
    assert res["status"] == "no_races" and "開催なし" in LL.render(res)


def test_reuse_saved_picks(tmp_path):
    LL.save(tmp_path, _result("2026-12-13", "20261212T120000Z"))
    assert LL.load_latest(tmp_path, "2026-12-13")["created_at"] == "20261212T120000Z"
    assert LL.load_latest(tmp_path, "2026-12-14") is None
    assert "2026-12-13" in LL.latest_markdown(tmp_path, "2026-12-13")


def test_rebuild_keeps_old(tmp_path):
    LL.save(tmp_path, _result("2026-12-13", "20261212T120000Z"))
    LL.save(tmp_path, _result("2026-12-13", "20261213T000000Z"))
    assert len(list((tmp_path / "20261213").glob("*.json"))) == 2
    assert LL.load_latest(tmp_path, "2026-12-13")["created_at"] == "20261213T000000Z"


# ---- nn_picks の再利用の判定（data/ は読まない）----
def _load_picks(monkeypatch, tmp_path, calls, build_dir=None, check_fail=False):
    import json
    import types
    bdir = build_dir or tmp_path / "b"
    bdir.mkdir(exist_ok=True)
    if not (bdir / "build.json").exists():
        (bdir / "build.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")

    class CheckFailed(RuntimeError):
        pass

    def predict_day(b, day, model):
        calls.append("predict")
        if check_fail:
            raise CheckFailed("x")
        return _result(day, "20261214T000000Z")

    lp = types.SimpleNamespace(predict_day=predict_day, CheckFailed=CheckFailed)
    lb = types.SimpleNamespace(build=lambda day, dedupe=True: (calls.append("build"), bdir)[1])
    nm = types.SimpleNamespace(default_ftp_final_record=lambda: {"id": "ftp_final"})
    monkeypatch.setitem(sys.modules, "live_predict", lp)
    monkeypatch.setitem(sys.modules, "live_build", lb)
    monkeypatch.setitem(sys.modules, "nn_model", nm)
    spec = importlib.util.spec_from_file_location("nn_picks", _DIR / "nn_picks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _prep_root(tmp_path, status):
    LL.active_model(tmp_path, default=DEFAULT)
    r = _result("2026-12-13", "20261212T120000Z")
    r["status"] = status
    LL.save(tmp_path / "picks", r)


def test_nn_picks_reuses_ok(tmp_path, monkeypatch):
    calls = []
    mod = _load_picks(monkeypatch, tmp_path, calls)
    _prep_root(tmp_path, "ok")
    assert mod.main(["--date", "2026-12-13", "--root", str(tmp_path)]) == 0
    assert calls == []


@pytest.mark.parametrize("status", ["not_final", "no_races"])
def test_nn_picks_rebuilds_when_not_ok(tmp_path, monkeypatch, capsys, status):
    calls = []
    mod = _load_picks(monkeypatch, tmp_path, calls)
    _prep_root(tmp_path, status)
    assert mod.main(["--date", "2026-12-13", "--root", str(tmp_path)]) == 0
    assert calls == ["build", "predict"]
    assert "やり直す" in capsys.readouterr().out
    assert len(list((tmp_path / "picks" / "20261213").glob("*.json"))) == 2
    assert LL.load_latest(tmp_path / "picks", "2026-12-13")["created_at"] == "20261214T000000Z"


def test_nn_picks_exit_codes(tmp_path, monkeypatch):
    LL.active_model(tmp_path, default=DEFAULT)
    calls = []
    bad = tmp_path / "nobuild"
    bad.mkdir()
    mod = _load_picks(monkeypatch, tmp_path, calls)
    assert mod.main(["--date", "2026-12-13", "--root", str(tmp_path), "--build", str(bad)]) == 1
    assert "predict" not in calls
    mod = _load_picks(monkeypatch, tmp_path, calls, check_fail=True)
    assert mod.main(["--date", "2026-12-13", "--root", str(tmp_path)]) == 2


# ---- 候補モデル (Task 9) ----
def test_candidate_periods_disjoint():
    p = LL.candidate_periods("2026-12-06", holdout_weeks=12)
    assert p["train"] == ("2025-01-01", "2026-09-13") and p["compare"] == ("2026-09-14", "2026-12-06")


def test_candidate_periods_holdout_weeks():
    p = LL.candidate_periods("2026-12-06", holdout_weeks=4)
    assert p["train"][1] == "2026-11-08" and p["compare"] == ("2026-11-09", "2026-12-06")
    with pytest.raises(ValueError):
        LL.candidate_periods("2025-02-01", holdout_weeks=12)   # 学習期間が空になる


def test_candidate_thresholds_use_predictions_only():
    rng = np.random.default_rng(0)
    n = 200
    act = pd.DataFrame({"eh_n": rng.uniform(1.0, 2.3, n), "hits": rng.integers(0, 4, n)})
    cand = pd.DataFrame({"eh_n": rng.uniform(0.8, 2.0, n), "hits": rng.integers(0, 4, n)})
    base = LL.candidate_thresholds(act, 1.79, 1.97, cand)
    # 結果（hits）をどう変えても閾値は変わらない
    act2, cand2 = act.copy(), cand.copy()
    act2["hits"] = rng.permutation(act2["hits"].to_numpy()) * 0 + 3
    cand2["hits"] = rng.permutation(cand2["hits"].to_numpy())
    assert LL.candidate_thresholds(act2, 1.79, 1.97, cand2) == base
    # 選ぶ件数が採用中のモデルと同じ
    t_main, t_sub = base
    assert (cand["eh_n"] >= t_main).sum() == (act["eh_n"] >= 1.79).sum()
    assert (cand["eh_n"] >= t_sub).sum() == (act["eh_n"] >= 1.97).sum()
    # 渡した列は eh_n だけ（hits が無くても動く）
    assert LL.candidate_thresholds(act[["eh_n"]], 1.79, 1.97, cand[["eh_n"]]) == base


def _nn_candidate():
    spec = importlib.util.spec_from_file_location("nn_candidate", _DIR / "nn_candidate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cand_root(tmp_path):
    rec = {"id": "c1", "seeds": [0], "note": "x", "t_main": 1.0, "t_sub": 2.0}
    LL._write_json(LL.model_path(tmp_path, "c1"), rec)
    (tmp_path / "candidates" / "c1").mkdir(parents=True)
    (tmp_path / "candidates" / "c1" / "report.md").write_text("# r\n", encoding="utf-8")


def test_verify_candidate_records_success(tmp_path):
    nc = _nn_candidate()
    _cand_root(tmp_path)
    seen = {}
    nc.verify_candidate(tmp_path, "c1", lambda m: seen.update(m=m) or {"0": {"rows": 5, "max_abs_diff": 0.0}})
    assert seen["m"]["id"] == "c1"   # load_model で読み直したもの
    assert LL.load_model(tmp_path, "c1")["sanity_2025"]["ok"] is True
    assert "健全性 2025" in (tmp_path / "candidates/c1/report.md").read_text(encoding="utf-8")


def test_verify_candidate_failure_fails_and_blocks_adopt(tmp_path):
    nc = _nn_candidate()
    _cand_root(tmp_path)

    def bad(m):
        raise nc.LP.CheckFailed("|差| 1e-3")
    with pytest.raises(SystemExit) as e:
        nc.verify_candidate(tmp_path, "c1", bad)
    assert e.value.code == 1
    m = LL.load_model(tmp_path, "c1")
    assert m["status"] == "sanity_failed" and m["sanity_2025"]["ok"] is False
    with pytest.raises(ValueError):
        LL.adopt(tmp_path, "c1", "r", force=True)
