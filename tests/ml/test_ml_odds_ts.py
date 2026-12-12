"""scripts/ml/nn/odds_ts.py（時系列オッズ O1 の解析と発表時刻の組み立て）と roi_odds.harville_top3。"""
from __future__ import annotations

import gzip
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_DIR = Path(__file__).resolve().parents[2] / "scripts/ml/nn"
sys.path.insert(0, str(_DIR))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load("odds_ts")


def _record(race_id: str, mdhm: str, kubun: str, tan: dict, fuku: dict) -> bytes:
    r = bytearray(b" " * T.REC)
    r[0:2] = b"O1"
    r[2:3] = kubun.encode()
    r[11:27] = race_id.encode()
    r[27:35] = mdhm.encode()
    for k, (u, o) in enumerate(tan.items()):
        r[43 + 8 * k:43 + 8 * k + 8] = f"{u:02d}{o:04d}01".encode()
    for k, (u, (lo, hi)) in enumerate(fuku.items()):
        r[267 + 12 * k:267 + 12 * k + 12] = f"{u:02d}{lo:04d}{hi:04d}01".encode()
    return bytes(r)


def test_parse_slots_positions_and_missing():
    rec = _record("2020010506010101", "01050950", "1", {1: 32, 3: 1234, 5: 0}, {1: (11, 15), 3: (250, 480)})
    tan, fl, fh = T.parse_slots(rec)
    assert tan[0] == pytest.approx(3.2) and tan[2] == pytest.approx(123.4)
    assert np.isnan(tan[4])          # 0 はオッズ無し（取消など）
    assert np.isnan(tan[1])          # 空き
    assert fl[0] == pytest.approx(1.1) and fh[0] == pytest.approx(1.5)
    assert fl[2] == pytest.approx(25.0) and fh[2] == pytest.approx(48.0)


def test_read_month_year_boundary(tmp_path):
    # 1/5 のレースの前日発売が 12/31 に発表された時点 → 前の年の 12/31
    recs = [_record("2020010506010101", "12311830", "1", {1: 50}, {}),
            _record("2020010506010101", "01050950", "1", {1: 32}, {}),
            _record("2020010506010101", "01051010", "4", {1: 30}, {})]
    p = tmp_path / "202001.bin.gz"
    with gzip.open(p, "wb") as f:
        f.write(b"".join(recs))
    h, data = T.read_month(p)
    assert str(h["t"].iloc[0]) == "2019-12-31 18:30:00"
    assert str(h["t"].iloc[1]) == "2020-01-05 09:50:00"
    assert h["kubun"].tolist() == ["1", "1", "4"]
    assert len(data) == 3 * T.REC


def test_harville_top3_sums_to_three():
    pytest.importorskip("torch")      # roi_odds は roi_lib → nnlib（torch）を読む
    pytest.importorskip("scipy")
    R = _load("roi_odds")
    p = np.array([0.5, 0.2, 0.15, 0.1, 0.05])
    h = R.harville_top3(p)
    assert h.sum() == pytest.approx(3.0)
    assert np.all(np.diff(h) <= 0)    # 勝率の順に並ぶ
    assert R.harville_top3(np.array([0.4, 0.3, 0.3])) == pytest.approx(np.ones(3))
