"""前日単勝の時点制約、抽出、精算、区間のテスト。"""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ml/nn"))
from preday_value import data, features, policy


def test_daily_previous_days_only():
    vals = pd.Series([1.0, 4.0, 5.0, 6.0, 7.0])
    group = pd.Series([1, 2, 1, 1, 2])
    day = pd.Series([1, 1, 2, 2, 2])
    assert list(features.daily(vals, group, day)) == [0, 0, 1, 1, 4]


def horses():
    rows = []
    for t in range(3):
        for i in range(1, 6):
            day = 20200101 + t
            rows.append(
                dict(
                    rid=day * 10**8 + 5010101,
                    u=i,
                    frame=i,
                    yr=2020,
                    n=5,
                    id=i,
                    day=day,
                    date=t,
                    active=True,
                    j=i,
                    J=i,
                    K=54,
                    kg=54,
                    region=1,
                    sex=1,
                    age=3,
                    blink=0,
                    venue=5,
                    dist=1600,
                    track=11,
                    cond=703,
                    cl=1,
                    spec=12,
                    hand=3,
                    tr=i,
                    pos=i,
                    odds=2 * i,
                    pop=i,
                    c1=i,
                    c2=i,
                    c3=i,
                    c4=i,
                    going=1,
                    weight=450,
                    delta=2,
                    finish=34,
                    sec=95 + i,
                    first=34,
                    last=35,
                    gap=i - 1,
                    abnormal=0,
                )
            )
    return pd.DataFrame(rows)


def test_scratches_and_results_are_not_inputs_on_the_day():
    h = horses()
    baseline = features.features(h, 2020)
    h.loc[5, ["active", "abnormal", "odds", "pos", "j", "weight", "kg", "finish"]] = [
        False,
        1,
        np.nan,
        np.nan,
        2,
        0,
        52,
        np.nan,
    ]
    h.loc[6, ["pos", "c1", "c4", "odds"]] = [1, 1, 1, 1.7]
    h.loc[5:9, "going"] = 3
    changed = features.features(h, 2020)
    pd.testing.assert_frame_equal(
        baseline.iloc[:10], changed.iloc[:10], check_exact=True
    )
    assert changed.loc[10, "runs"] == 1
    assert baseline.loc[10, "runs"] == 2
    assert changed.loc[11, "priorPos"] == 1


def predictions():
    rid = [2020010105010101 + i for i in range(4)] + [2020010205010101]
    x = pd.DataFrame(
        dict(rid=np.repeat(rid, 10), u=np.tile(np.arange(1, 11), 5), n=10, p=0.1, q=0.1)
    )
    x.loc[0, "p"] = 0.19
    x.loc[1, "p"] = 0.01
    return x


def test_daily_percentile_and_tie_order():
    ans = policy.tickets(predictions().sample(frac=1, random_state=0))
    assert ans.u.tolist() == [1, 10]
    assert ans.units.tolist() == [9, 9]


def test_missing_runner_rejected():
    with pytest.raises(ValueError):
        policy.tickets(predictions().iloc[1:])


def test_refund_and_payout_per_unit():
    picks = pd.DataFrame(dict(rid=[1, 1, 2, 2], u=[1, 2, 1, 2], units=[3, 1, 2, 1]))
    runners = picks[["rid", "u"]].assign(
        active=[True, False, True, True], pos=[1, np.nan, 3, 1]
    )
    races = pd.DataFrame(
        dict(rid=[1, 2], henkan_umaban=["02", None], fuseiritu=None, tokubarai=None)
    )
    pay = pd.DataFrame(dict(rid=[1, 2], u=[1, 2], payout_yen=[210, 130]))
    ans = policy.settle(picks, runners, races, pay)
    assert ans.cost.tolist() == [300, 0, 200, 100]
    assert ans.paid.tolist() == [630, 0, 0, 130]
    with pytest.raises(ValueError):
        policy.settle(picks, runners, races, pay.iloc[:1])


def test_ratio_is_cost_weighted_and_zero_days_excluded():
    d = pd.DataFrame(dict(cost=[100, 300, 0], paid=[200, 0, 0]))
    s = policy.interval(d)
    assert s["days"] == 2
    assert s["roi"] == 0.5
    assert (s["lo"], s["hi"]) == (0, 2)
    assert s["m2se"] == -1
    assert not s["passed"]


def test_inclusive_lower_bound():
    d = pd.DataFrame(dict(cost=[100, 200, 300], paid=[100, 200, 300]))
    assert policy.interval(d)["passed"]


def test_wrong_digest_stops_before_reading_results(tmp_path):
    (tmp_path / "picks2016.csv").write_text("bad", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        policy.evaluate(tmp_path, 2016, "000")
    assert not (tmp_path / "evaluation2016.json").exists()


def test_frozen_picks_and_one_time_evaluation(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    market = tmp_path / "market"
    market.mkdir()
    monkeypatch.setattr(data, "P", [market])
    x = predictions()
    x["rid"] -= 4 * 10**12
    x[["rid", "u", "n"]].to_parquet(tmp_path / "histnet2016.pq")
    logits = np.zeros((4, len(x), 9))
    logits[:3, :, 1] = np.log(x.p.to_numpy())
    # The final epoch must not influence the picks.
    logits[3, 1, 1] = 1000
    for task in range(3):
        for seed in range(4):
            np.savez(tmp_path / f"histnet2016_{task}_{seed}.npz", pred=logits)
    picks = policy.tickets(policy.ensemble(tmp_path, 2016))
    assert picks.u.tolist() == [1, 10]
    csv = tmp_path / "picks2016.csv"
    picks.to_csv(csv, index=False)
    runners = x[["rid", "u"]].assign(yr=2016, active=True, pos=x.u)
    runners.to_parquet(tmp_path / "all.pq")
    races = pd.DataFrame({"race_id": x.rid.unique()})
    races.assign(henkan_umaban=None, fuseiritu=None, tokubarai=None).to_csv(
        market / "payout_races.csv", index=False
    )
    races.assign(combination="01", payout_yen=220, bet_type="tansyo").to_csv(
        market / "payouts.csv", index=False
    )
    policy.evaluate(tmp_path, 2016, policy.digest(csv))
    result = json.loads((tmp_path / "evaluation2016.json").read_text())
    assert result["overall"]["roi"] == 1.1
    assert result["overall"]["passed"] is False
    with pytest.raises(FileExistsError):
        policy.evaluate(tmp_path, 2016, policy.digest(csv))
