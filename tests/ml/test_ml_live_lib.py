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
    assert "取り込み 2026-12-12 10:00" in s
    assert "取消の反映は未確認" in s and "対象外" in s
    assert "取消の反映は未確認" not in LL.render(_render_base(picks=pk))
    # 未確認のときに「反映」とは書かない（2つの文が矛盾しないように片方だけ）
    assert "時点まで反映" not in s
    assert "時点まで反映" in LL.render(_render_base(picks=pk))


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


def test_adopt_requires_sanity_ok_for_candidates(tmp_path):
    LL.active_model(tmp_path, default=DEFAULT)
    p = tmp_path / "models" / "ft1" / "model.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"id": "ft1", "note": "", "base": "ftp_final"}
    p.write_text(__import__("json").dumps(rec), encoding="utf-8")           # 検査の前に止まった候補
    with pytest.raises(ValueError, match="健全性"):
        LL.adopt(tmp_path, "ft1", reason="x", force=True)
    p.write_text(__import__("json").dumps({**rec, "sanity_2025": {"ok": True}}), encoding="utf-8")
    LL.adopt(tmp_path, "ft1", reason="x")
    assert LL.active_model(tmp_path)["id"] == "ft1"


def test_rollback_without_history(tmp_path):
    LL.active_model(tmp_path, default=DEFAULT)
    with pytest.raises(ValueError):
        LL.rollback(tmp_path)


def _load_lp():
    spec = importlib.util.spec_from_file_location("live_predict", _DIR / "live_predict.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _result(day, created, **kw):
    # モデル・T・dedupe は DEFAULT（dedupe キーなし = 除く）と同じ。nn_picks の再利用の条件を満たす
    r = {"status": "ok", "date": day, "created_at": created, "fetched_at": "x", "model_id": "ftp_final",
         "t_main": DEFAULT["t_main"], "t_sub": DEFAULT["t_sub"], "dedupe": True, "versions": {},
         "races_total": 0, "races_target": 0, "races_with_result": 0, "picks": []}
    r.update(kw)
    return r


def test_no_races_day():
    LP = _load_lp()
    res = LP.result_for_empty_day("2026-12-15", model={"id": "ftp_final", "t_main": 1.79, "t_sub": 1.96},
                                  fetched_at="2026-12-14T12:00:00+09:00")
    assert res["status"] == "no_races" and "開催なし" in LL.render(res)


def test_target_day_not_found():
    LP = _load_lp()
    bj = {"scratches_not_found": [["2026121306050811", "05"], ["2026121406050801", "01"]],
          "scratches_unmatched": [["2026121306050811", "05"], ["2026121306050812", "03"]]}
    assert LP.target_day_not_found(bj, "2026-12-13") == [["2026121306050811", "05"]]
    # 古い build（not_found が無い）は unmatched で代える。ピン留め（null）は空
    assert LP.target_day_not_found({"scratches_unmatched": [["2026121306050812", "03"]]}, "2026-12-13") \
        == [["2026121306050812", "03"]]
    assert LP.target_day_not_found({"scratches_not_found": None, "scratches_unmatched": None}, "2026-12-13") == []


def _fake_day(tmp_path, monkeypatch, not_found):
    """predict_day を表なしで動かす。make_races に着いたら Reached を投げる。"""
    import json
    LP = _load_lp()

    class Reached(Exception):
        pass
    rows = pd.DataFrame({"race_id": ["2026121306050811"] * 2, "umaban": ["01", "02"],
                         "race_date": pd.Timestamp("2026-12-13"), "has_result": False})
    monkeypatch.setattr(LP, "_prepare", lambda b, d: (rows, pd.DataFrame(index=rows.index), {"num": [], "cat": []},
                                                      None, None))
    monkeypatch.setattr(LP, "sanity_2025", lambda *a: {})
    monkeypatch.setattr(LP, "_races_on_day", lambda v, d: (1, pd.DataFrame()))
    monkeypatch.setattr(LP.L, "make_races", lambda *a: (_ for _ in ()).throw(Reached()))
    b = tmp_path / "b"
    b.mkdir()
    (b / "build.json").write_text(json.dumps({
        "status": "complete", "race_version": "R", "training_version": "T", "dataset_id": "D",
        "scratches_fetched": True, "scratches_count": 0, "dedupe": True,
        "scratches_unmatched": not_found, "scratches_not_found": not_found}), encoding="utf-8")
    return LP, b, Reached


def test_predict_day_stops_on_target_day_scratch_not_found(tmp_path, monkeypatch):
    # 対象日の取消が版のどの馬にも当たらなければ止める（nn_picks は終了コード 2。レビュー I-5）
    LP, b, Reached = _fake_day(tmp_path, monkeypatch, [["2026121306050811", "05"]])
    with pytest.raises(LP.CheckFailed, match="当たらない"):
        LP.predict_day(b, "2026-12-13", {"id": "m", "drops": [], "t_main": 1.8, "t_sub": 2.0})


def test_predict_day_ignores_other_day_scratch(tmp_path, monkeypatch):
    LP, b, Reached = _fake_day(tmp_path, monkeypatch, [["2026121406050801", "05"]])
    with pytest.raises(Reached):     # 検査を通って予測に進む
        LP.predict_day(b, "2026-12-13", {"id": "m", "drops": [], "t_main": 1.8, "t_sub": 2.0})


def test_render_shows_scratches_not_found():
    s = LL.render(_render_base(scratches_not_found=[["2026121306050811", "05"]]))
    assert "当たらなかった取消" in s and "2026121306050811" in s
    assert "当たらなかった取消" not in LL.render(_render_base())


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
def _load_picks(monkeypatch, tmp_path, calls, build_dir=None, check_fail=False, build_args=None):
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

    def build(day, *, dedupe, reuse):     # 既定値を持たせない: nn_picks が両方を明示して渡すこと
        calls.append("build")
        if build_args is not None:
            build_args.append({"day": day, "dedupe": dedupe, "reuse": reuse})
        return bdir

    lp = types.SimpleNamespace(predict_day=predict_day, CheckFailed=CheckFailed)
    lb = types.SimpleNamespace(build=build)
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


def test_nn_picks_rebuild_refetches_build(tmp_path, monkeypatch):
    # --rebuild は保存済みの予想だけでなく build も再利用しない（当日朝の取消を取り直す。レビュー I-1）
    calls, args = [], []
    mod = _load_picks(monkeypatch, tmp_path, calls, build_args=args)
    _prep_root(tmp_path, "ok")
    assert mod.main(["--date", "2026-12-13", "--root", str(tmp_path), "--rebuild"]) == 0
    assert calls == ["build", "predict"]
    assert args == [{"day": "2026-12-13", "dedupe": True, "reuse": False}]


def test_nn_picks_without_rebuild_allows_build_reuse(tmp_path, monkeypatch):
    calls, args = [], []
    mod = _load_picks(monkeypatch, tmp_path, calls, build_args=args)
    LL.active_model(tmp_path, default=DEFAULT)
    assert mod.main(["--date", "2026-12-13", "--root", str(tmp_path)]) == 0
    assert args == [{"day": "2026-12-13", "dedupe": True, "reuse": True}]


@pytest.mark.parametrize("record, flag, want", [
    ({}, [], True),                       # 記録に dedupe が無ければ除く
    ({"dedupe": True}, [], True),
    ({"dedupe": False}, [], False),       # モデルの記録に従う
    ({"dedupe": True}, ["--no-dedupe"], False),
])
def test_nn_picks_dedupe_follows_model_record(tmp_path, monkeypatch, record, flag, want):
    calls, args = [], []
    mod = _load_picks(monkeypatch, tmp_path, calls, build_args=args)
    LL.active_model(tmp_path, default={**DEFAULT, **record})
    assert mod.main(["--date", "2026-12-13", "--root", str(tmp_path), *flag]) == 0
    assert [a["dedupe"] for a in args] == [want]


@pytest.mark.parametrize("change", [
    {"model_id": "cand1"}, {"t_main": 1.5}, {"t_sub": 2.5}, {"dedupe": False}, {"dedupe": None},
])
def test_nn_picks_does_not_reuse_other_model(tmp_path, monkeypatch, capsys, change):
    # 保存は ok でも、モデル・T・重複除去が採用中と違えば使わない（レビュー I-3）
    calls = []
    mod = _load_picks(monkeypatch, tmp_path, calls)
    LL.active_model(tmp_path, default=DEFAULT)
    LL.save(tmp_path / "picks", _result("2026-12-13", "20261212T120000Z", **change))
    assert mod.main(["--date", "2026-12-13", "--root", str(tmp_path)]) == 0
    assert calls == ["build", "predict"]
    assert "使わない" in capsys.readouterr().out


def test_nn_picks_does_not_reuse_saved_without_dedupe(tmp_path, monkeypatch):
    # dedupe を記録していない古い保存は使わない
    calls = []
    mod = _load_picks(monkeypatch, tmp_path, calls)
    LL.active_model(tmp_path, default=DEFAULT)
    r = _result("2026-12-13", "20261212T120000Z")
    del r["dedupe"]
    LL.save(tmp_path / "picks", r)
    assert mod.main(["--date", "2026-12-13", "--root", str(tmp_path)]) == 0
    assert calls == ["build", "predict"]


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


def test_check_compare_after_fit():
    # 比較期間は、基にするモデルが結果を使った最後の日より後でなければならない（レビュー I-2）
    p = LL.candidate_periods("2026-12-06", holdout_weeks=12)          # 比較 2026-09-14〜
    # fit_range が null（ftp_final）は 2024-12-31 まで使ったとみなす
    assert LL.check_compare_after_fit({"id": "ftp_final", "fit_range": None}, p) == "2024-12-31"
    assert LL.check_compare_after_fit({"id": "c", "fit_range": ["2025-01-01", "2026-09-13"]}, p) == "2026-09-13"
    for end in ("2026-09-14", "2026-10-01"):                           # 当日・後ろ
        with pytest.raises(ValueError):
            LL.check_compare_after_fit({"id": "c", "fit_range": ["2025-01-01", end]}, p)
    # null の扱い: 比較期間が 2024 年に掛かれば拒む
    with pytest.raises(ValueError):
        LL.check_compare_after_fit({"id": "ftp_final", "fit_range": None},
                                   {"train": ("2024-01-01", "2024-06-30"), "compare": ("2024-07-01", "2025-01-31")})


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


def test_nn_picks_build_option_checks_date_and_dedupe(tmp_path, monkeypatch, capsys):
    import json
    calls = []
    b = tmp_path / "given"
    b.mkdir()
    mod = _load_picks(monkeypatch, tmp_path, calls, build_dir=b)
    LL.active_model(tmp_path, default={**DEFAULT, "dedupe": True})
    args = ["--date", "2026-12-13", "--root", str(tmp_path), "--build", str(b)]
    for meta, why in (({"date": "2026-12-06", "dedupe": True}, "日付が違う"),
                      ({"date": "2026-12-13", "dedupe": False}, "重複除去が違う")):
        (b / "build.json").write_text(json.dumps({"status": "complete", **meta}), encoding="utf-8")
        assert mod.main(args) == 1
        assert why in capsys.readouterr().err
    assert calls == []                                   # 予測もしない
    (b / "build.json").write_text(json.dumps({"status": "complete", "date": "2026-12-13", "dedupe": True}),
                                  encoding="utf-8")
    assert mod.main(args) == 0 and calls == ["predict"]  # build は作らない


def test_nn_picks_rejects_rebuild_with_build(tmp_path, monkeypatch):
    calls = []
    mod = _load_picks(monkeypatch, tmp_path, calls)
    LL.active_model(tmp_path, default=DEFAULT)
    with pytest.raises(SystemExit) as e:
        mod.main(["--date", "2026-12-13", "--root", str(tmp_path), "--rebuild", "--build", str(tmp_path / "b")])
    assert e.value.code == 1 and calls == []              # 引数の誤りは 1（2 は検査の失敗）
    with pytest.raises(SystemExit) as e:
        mod.main(["--date", "2026-13-01", "--root", str(tmp_path)])
    assert e.value.code == 1


def test_nn_picks_build_ignores_saved_picks(tmp_path, monkeypatch, capsys):
    # 保存済みの ok の予想があっても、--build は検査してその build から予測する（レビューの再指摘 1）
    import json
    calls = []
    b = tmp_path / "given"
    b.mkdir()
    mod = _load_picks(monkeypatch, tmp_path, calls, build_dir=b)
    _prep_root(tmp_path, "ok")
    args = ["--date", "2026-12-13", "--root", str(tmp_path), "--build", str(b)]
    (b / "build.json").write_text(json.dumps({"status": "failed", "date": "2026-12-06", "dedupe": False}),
                                  encoding="utf-8")
    assert mod.main(args) == 1 and calls == []
    (b / "build.json").write_text(json.dumps({"status": "complete", "date": "2026-12-13",
                                              "dedupe": bool(LL.active_model(tmp_path).get("dedupe", True))}),
                                  encoding="utf-8")
    assert mod.main(args) == 0 and calls == ["predict"]
    assert mod.main(["--date", "20261213", "--root", str(tmp_path), "--build", str(b)]) == 0   # 日付の書き方をそろえる


def test_candidate_build_mismatch_dedupe():
    nc = _nn_candidate()
    assert nc.build_mismatch({"dedupe": True}, {"id": "a", "dedupe": True}) is None
    assert nc.build_mismatch({"dedupe": False}, {"id": "a", "dedupe": False}) is None
    assert "重複除去" in nc.build_mismatch({"dedupe": False}, {"id": "a", "dedupe": True})
    assert "重複除去" in nc.build_mismatch({"dedupe": True}, {"id": "a", "dedupe": False})
    assert nc.build_mismatch({"dedupe": True}, {"id": "a"}) is None     # キーが無いモデルは除く（nn_picks と同じ）


def test_candidate_precheck_active():
    nc = _nn_candidate()
    seen = []
    assert nc.precheck_active({"id": "a"}, lambda m: seen.append(m["id"]) or {"0": {}}) == {"0": {}}
    assert seen == ["a"]

    def bad(m):
        raise nc.LP.CheckFailed("|差| 1e-3")
    with pytest.raises(SystemExit, match="採用中 a の健全性"):
        nc.precheck_active({"id": "a"}, bad)


def test_candidate_run_calls_precheck_after_exists_check_and_before_writes():
    # run() の中の順序: 既にある候補の拒否 → 採用中の健全性 → 書き込み（mdir.mkdir）
    src = (_DIR / "nn_candidate.py").read_text(encoding="utf-8")
    body = src[src.index("def run("):]
    i_exists, i_pre, i_mkdir = (body.index("は既にある"), body.index("precheck_active(active"),
                                body.index("mdir.mkdir"))
    assert i_exists < i_pre < i_mkdir


def test_rollback_to_smoke_needs_force(tmp_path):
    LL.active_model(tmp_path, default=DEFAULT)
    _write_model(tmp_path, "sm", note="smoke test")
    LL.adopt(tmp_path, "sm", reason="x", force=True)
    LL.adopt(tmp_path, "ftp_final", reason="back")       # 実データと同じ: 最後の履歴は sm → ftp_final
    before = (tmp_path / "history.jsonl").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="smoke"):
        LL.rollback(tmp_path)
    assert (tmp_path / "history.jsonl").read_text(encoding="utf-8") == before   # 拒んだら何も書かない
    assert LL.rollback(tmp_path, force=True) == "sm"
