"""scripts/ml/nn/roi_lib.py の払戻の引き方と回収率の区間。"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")   # roi_lib は nnlib（torch）を読む

_DIR = Path(__file__).resolve().parents[2] / "scripts/ml/nn"
sys.path.insert(0, str(_DIR))
_spec = importlib.util.spec_from_file_location("roi_lib", _DIR / "roi_lib.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def _payouts(pay: dict, henkan: dict | None = None):
    p = object.__new__(R.Payouts)
    p.pay, p.henkan, p.races = pay, henkan or {}, {k[0] for k in pay}
    return p


def test_ticket_formats_and_refund():
    p = _payouts({("r1", "fukusyo", "08"): 140.0, ("r1", "wide", "03-08"): 450.0,
                  ("r1", "sanrentan", "08-03-05"): 9000.0},
                 henkan={"r1": {"05"}})
    assert p.ticket("r1", "複勝", ("08",)) == (100.0, 140.0)
    assert p.ticket("r1", "複勝", ("03",)) == (100.0, 0.0)          # 外れ
    assert p.ticket("r1", "ワイド", ("08", "03")) == (100.0, 450.0)  # 組は昇順に並べ直す
    assert p.ticket("r1", "3連単", ("08", "03", "06")) == (100.0, 0.0)  # 着順どおり、並べ直さない
    assert p.ticket("r1", "複勝", ("05",)) == (0.0, 0.0)            # 返還馬は買わなかったのと同じ
    assert p.ticket("r1", "3連単", ("08", "03", "05")) == (0.0, 0.0)


def test_roi_ci_ratio_and_cluster_se():
    cost = np.array([100.0, 100, 100, 100, 0])
    ret = np.array([200.0, 0, 100, 60, 999])   # 購入額 0 の行は数えない
    days = np.array(["a", "a", "b", "c", "c"])
    d = R.roi_ci(cost, ret, days, n_boot=2000)
    assert d["n"] == 4 and d["days"] == 3
    assert d["roi"] == pytest.approx(360 / 400)
    # 開催日ごとの e = r − roi·c: a: 200 − 180 = 20, b: 100 − 90 = 10, c: 60 − 90 = −30
    se = np.sqrt(3 / 2 * (20 ** 2 + 10 ** 2 + 30 ** 2)) / 400
    assert d["se"] == pytest.approx(se)
    assert d["m2se"] == pytest.approx(0.9 - 2 * se)
    assert d["lo"] <= d["roi"] <= d["hi"]


def test_roi_ci_empty():
    assert R.roi_ci(np.zeros(3), np.zeros(3), np.array(["a", "b", "c"]))["n"] == 0
