"""単勝の払戻を SE の確定単勝オッズから作る（払戻の版 HR が無い 2021-08 以前のため）。

払戻 = 確定単勝オッズ × 100（1着の馬だけ）。単勝オッズは払戻を 100円で割った値なので、控除（20%）と10円未満の切り捨ては織り込み済み。
1着同着の馬は 確定単勝オッズ × 100 × 0.5 とする（同着の払戻は票を分けて計算するので、確定オッズと一致しない。近似で、
2021-09 以降の実払戻との比は中央値 1.00・範囲 0.67〜1.36。保守的とは限らない。件数は少なく、照合では同着を除いて一致を確かめる）。取消・除外の馬は NN の予測の表に無い（返還は発生しない）。

  python scripts/ml/nn/roi_win.py check     # 2021-09 以降で HR の単勝払戻と照合する
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roi_lib as R  # noqa: E402

V40 = R.ROOT / "data/_40y/versions"
SE_VERSIONS = ["20261018T155011Z", "20261209T031513Z"]   # 〜2026-10-18 と 10-17〜12-06（重なる行は後の版）
DEAD_HEAT_FACTOR = 0.5


def se_win(min_year: int = 2019) -> pd.DataFrame:
    out = []
    for v in SE_VERSIONS:
        d = pd.read_csv(V40 / v / "race_horses.csv", dtype=str,
                        usecols=["race_id", "umaban", "result_kakutei_jyuni", "result_dochaku_kubun", "result_odds", "data_kubun"])
        d = d[d["race_id"].str[:4].astype(int) >= min_year]
        d["v"] = v
        out.append(d)
    d = pd.concat(out, ignore_index=True).drop_duplicates(["race_id", "umaban"], keep="last")
    d["odds"] = pd.to_numeric(d["result_odds"], errors="coerce")
    d["pos"] = pd.to_numeric(d["result_kakutei_jyuni"], errors="coerce")
    n1 = d[d["pos"] == 1].groupby("race_id").size()
    d["dead_heat_win"] = d["race_id"].map(n1).fillna(0).to_numpy() > 1
    d["win_pay"] = np.where(d["pos"] == 1, d["odds"] * 100 * np.where(d["dead_heat_win"], DEAD_HEAT_FACTOR, 1.0), 0.0)
    return d[["race_id", "umaban", "odds", "pos", "dead_heat_win", "win_pay"]]


def check():
    d = se_win(2021)
    pay = R.Payouts()
    w = d[d["pos"] == 1]
    w = w[w["race_id"].isin(pay.races)]
    hr = np.array([pay.pay.get((r, "tansyo", u), np.nan) for r, u in zip(w["race_id"], w["umaban"])])
    ok = ~w["dead_heat_win"].to_numpy()
    diff = np.abs(hr[ok] - w["win_pay"].to_numpy()[ok])
    print(f"照合 {ok.sum()} 頭（同着を除く）: 一致 {(diff < 0.5).sum()}、不一致 {(diff >= 0.5).sum()}、HR 無し {np.isnan(hr[ok]).sum()}")
    dh = w[~ok]
    if len(dh):
        r = hr[~ok] / dh["win_pay"].to_numpy()
        print(f"1着同着 {len(dh)} 頭: 実払戻 ÷ 近似（オッズ×100×{DEAD_HEAT_FACTOR}）の 中央値 {np.nanmedian(r):.2f} 最小 {np.nanmin(r):.2f} 最大 {np.nanmax(r):.2f}")
    bad = w[ok][diff >= 0.5].head(5)
    if len(bad):
        print(bad.to_string())


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
