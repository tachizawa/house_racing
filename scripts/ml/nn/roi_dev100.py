"""回収率 100% の見込みを開発データだけで測る（学習なし）。

盲検の期間は読み込み直後に捨てる:
  単勝   開発 2021-09-01〜2026-12-06（既に見た期間）／ 盲検 A 2019-01〜2021-08（捨てる）
  3連複  開発 2021-09-01〜2023-12-31 ／ 盲検 C 2024〜2025（捨てる。2026 は既見なので使わない）
オッズは選別に使わない（払戻の計算だけ）。

  python scripts/ml/nn/roi_dev100.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roi_lib as R  # noqa: E402
import roi_win as W  # noqa: E402

WIN_DEV = ("2021-09-01", "2026-12-06")
TRIO_DEV = ("2021-09-01", "2023-12-31")


def show(x, label, cost="cost", ret="ret"):
    d = R.roi_ci(x[cost].to_numpy(float), x[ret].to_numpy(float), x["date"].to_numpy(), n_boot=1000)
    print(f"  {label:34s} " + R.fmt(d))


def main():
    h = R.horse_table()
    h = h[(h["date"] >= WIN_DEV[0]) & (h["date"] <= WIN_DEV[1])].copy()     # 盲検 A（〜2021-08）を捨てる
    z2 = h[h["rk"] == 2].set_index("race_id")["z"]
    h["gap"] = h["z"] - h["race_id"].map(z2)
    pw2 = h[h["rk"] == 2].set_index("race_id")["pw"]
    h["pw_ratio"] = h["pw"] / h["race_id"].map(pw2)
    se = W.se_win(2021)
    h = h.merge(se[["race_id", "umaban", "win_pay"]], on=["race_id", "umaban"], how="left")
    assert h["win_pay"].notna().mean() > 0.999, h["win_pay"].isna().sum()
    h["win_pay"] = h["win_pay"].fillna(0)
    h["cost"], h["ret"] = 100.0, h["win_pay"]
    t = h[h["rk"] == 1]
    print(f"== 単勝（開発 {h['date'].min():%Y-%m-%d}〜{h['date'].max():%Y-%m-%d}、{t['race_id'].nunique()}R）")
    show(t, "1位すべて")
    for a, b in [(0, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .6), (.6, 1.1)]:
        show(t[(t["pw"] >= a) & (t["pw"] < b)], f"1位 pw∈[{a},{b})")
    for a, b in [(0, .25), (.25, .5), (.5, 1), (1, 1.5), (1.5, 9)]:
        show(t[(t["gap"] >= a) & (t["gap"] < b)], f"1位 gap∈[{a},{b})")
    for a, b in [(5, 9), (9, 13), (13, 16), (16, 19)]:
        show(t[(t["fs"] >= a) & (t["fs"] < b)], f"1位 頭数∈[{a},{b})")
    for k in [2, 3]:
        show(h[h["rk"] == k], f"{k}位すべて")
    print("== 単勝 年別（1位 pw≥0.4）")
    for y in range(2021, 2027):
        show(t[(t["pw"] >= .4) & (t["date"].dt.year == y)], f"{y}")

    # 3連複: 上位3頭の1点
    pay = R.Payouts()
    r3 = h[(h["rk"] <= 3) & (h["date"] <= TRIO_DEV[1])].groupby("race_id").agg(
        date=("date", "first"), eh_n=("eh_n", "first"), picks=("umaban", list), fs=("fs", "first"))   # 盲検 C（2024〜）を捨てる
    r3 = r3[r3.index.isin(pay.races)]
    cv = np.array([pay.ticket(rid, "3連複", tuple(p)) for rid, p in zip(r3.index, r3["picks"])])
    r3["cost"], r3["ret"] = cv[:, 0], cv[:, 1]
    print(f"== 3連複 上位3頭1点（開発 {r3['date'].min():%Y-%m-%d}〜{r3['date'].max():%Y-%m-%d}、{len(r3)}R）")
    show(r3, "全レース")
    for a, b in [(0, 1.4), (1.4, 1.6), (1.6, 1.8), (1.8, 2.0), (2.0, 3.1)]:
        show(r3[(r3["eh_n"] >= a) & (r3["eh_n"] < b)], f"eh_n∈[{a},{b})")
    for a, b in [(5, 9), (9, 13), (13, 16), (16, 19)]:
        show(r3[(r3["fs"] >= a) & (r3["fs"] < b)], f"頭数∈[{a},{b})")


if __name__ == "__main__":
    main()
