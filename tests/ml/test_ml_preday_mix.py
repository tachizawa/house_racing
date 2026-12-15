"""前日締切、確定した組の採番、返還、日単位の区間を検証する。"""

import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ml.nn.preday_mix import evaluation, market
from scripts.ml.nn.preday_value.policy import interval


@pytest.mark.parametrize("second", [False, True])
def test_previous_day_only_on_year_boundary(tmp_path, second):
    rid = b"2026010105010101"

    def row(created, hm, kind=b"1"):
        record = b"O1" + kind + created + rid + hm
        return (b"1234" + record).ljust(2046) if second else record.ljust(962)

    first = row(b"20251231", b"12310000")
    last = row(b"20251231", b"12312359")
    path = tmp_path / "one.gz"
    with gzip.open(path, "wb") as fp:
        fp.write(
            last
            + first
            + row(b"20260101", b"01010000")
            + row(b"20260101", b"12312300")
            + row(b"20251231", b"12312400")
            + row(b"20251231", b"12312200", b"2")
        )
    offset = 4 if second else 0
    assert market.records(path, second) == {int(rid): [first[offset:], last[offset:]]}


def example():
    horses = pd.DataFrame(
        {
            "rid": 7,
            "umaban": range(1, 11),
            "wakuban": [1, 2, 3, 4, 5, 6, 7, 7, 8, 8],
            "result_ijyo_cd": [1, 0, 0, 0, 0, 0, 0, 2, 0, 0],
        }
    )
    races = pd.DataFrame(
        [[7, 10, 8, None, None, "01;08", "1", "7"]],
        columns=[
            "rid",
            "toroku_tosu",
            "syusso_tosu",
            "fuseiritu",
            "tokubarai",
            "henkan_umaban",
            "henkan_wakuban",
            "henkan_dowaku",
        ],
    )
    pay = pd.DataFrame(
        [
            [7, "wakuren", "7-8", 250],
            [7, "sanrentan", "07-09-10", 1720],
            [7, "sanrentan", "07-10-09", 2640],
        ],
        columns=evaluation.KEYS + ["payout_yen"],
    )
    picks = pd.DataFrame(
        [
            [7, "wakuren", "01-02", 5],
            [7, "wakuren", "07-07", 10],
            [7, "wakuren", "07-08", 15],
            [7, "wakuren", "08-08", 5],
            [7, "sanrentan", "01-09-10", 3],
            [7, "sanrentan", "07-09-10", 1],
            [7, "sanrentan", "07-10-09", 2],
        ],
        columns=evaluation.KEYS + ["units"],
    )
    return picks, horses, races, pay


def test_refunds_dead_heat_and_same_frame():
    z = evaluation.settle(*example())
    assert z.cost.tolist() == [0, 0, 1500, 500, 0, 100, 200]
    assert z.paid.tolist() == [0, 0, 3750, 0, 0, 1720, 5280]
    assert z.void.sum() == 3


@pytest.mark.parametrize(
    "bad",
    [
        "duplicate",
        "no payout",
        "invalid frame",
        "repeat horse",
        "unknown",
        "units",
        "starters",
        "special",
        "void wins",
    ],
)
def test_invalid_bets_and_incomplete_results(bad):
    picks, h, r, pay = example()
    if bad == "duplicate":
        picks = pd.concat([picks, picks])
    if bad == "no payout":
        pay = pay.iloc[1:]
    if bad == "invalid frame":
        picks.loc[1, "combination"] = "02-02"
    if bad == "repeat horse":
        picks.loc[5, "combination"] = "07-07-09"
    if bad == "unknown":
        picks.loc[4, "combination"] = "07-14-09"
    if bad == "units":
        picks.loc[0, "units"] = 1
    if bad == "starters":
        r.loc[0, "syusso_tosu"] = 9
    if bad == "special":
        r.loc[0, "tokubarai"] = "wakuren"
    if bad == "void wins":
        pay.loc[0, "combination"] = "7-7"
    with pytest.raises(ValueError):
        evaluation.settle(picks, h, r, pay)


def test_interval_pools_whole_racing_days_and_uses_total_outlay():
    days = [20260104, 20260105, 20260207, 20260208, 20260314, 20260315]
    z = pd.DataFrame(
        {
            "day": days,
            "rid": range(6),
            "cost": [100, 200, 100, 0, 100, 300],
            "paid": [0, 380, 10, 0, 200, 400],
        }
    )
    z = pd.concat([z, z])
    ref = interval(z.groupby("day")[["cost", "paid"]].sum())
    result = evaluation.summary(z)
    assert result["days"] == 5
    assert result["roi"] == 990 / 800
    assert result["lo"] == ref["lo"]
    assert result["adjusted_lo"] <= result["lo"]
    assert result["nominal_pass"] == (ref["lo"] >= 1)


def test_hash_checked_before_reading_payouts(tmp_path):
    (tmp_path / "picks2026.csv").write_text("tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        evaluation.evaluate(tmp_path, 2026, "invalid")


def test_daily_ranking_and_integer_stakes():
    pytest.importorskip("torch")
    from scripts.ml.nn.preday_mix.policy import day_rank, trifecta_stakes

    assert day_rank([1, 1, 3, 2, 1], [1, 1, 1, 2, 2]).tolist() == [
        1 / 3,
        2 / 3,
        0,
        0,
        0.5,
    ]
    assert trifecta_stakes(
        np.array([0.1, 0.001, 0.00001]), np.array([0, 0.00125, 0.0024])
    ).tolist() == [10, 4, 0]
