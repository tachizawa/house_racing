"""複勝・ワイドの買い方を、選ぶ期間（2021-09〜2023）だけで探す。2024 年以降の行は読み込み直後に捨てる（見ない）。

馬ごとの候補の指標（どれも発走前に分かる。オッズは使わない）:
  qn  NN の P(3着以内)（レース内で合計 3 に正規化）
  pw  NN の勝率（softmax）
  gap 1位と2位の z の差
  eh_n レースの上位3頭の qn の和（既存の規則の指標）

  python scripts/ml/nn/roi_explore_fit.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roi_lib as R  # noqa: E402

FIT_END = "2023-12-31"


def fit_horses() -> pd.DataFrame:
    h = R.horse_table()
    h = h[h["date"] <= FIT_END].copy()          # ここで 2024 年以降を捨てる
    pay = R.Payouts()
    h = h[h["race_id"].isin(pay.races)].copy()
    z2 = h[h["rk"] == 2].set_index("race_id")["z"]
    h["gap"] = h["z"] - h["race_id"].map(z2)
    cv = [pay.ticket(r, "複勝", (u,)) for r, u in zip(h["race_id"], h["umaban"])]
    h["cost"], h["ret"] = np.array(cv).T
    h.loc[h["fs"] <= 4, "cost"] = 0     # 4頭以下は複勝の発売なし
    return h


def show(h, mask, label):
    s = h[mask]
    print(f"  {label:40s} {s['race_id'].nunique():5d}R " + R.fmt(R.roi_ci(s["cost"].to_numpy(), s["ret"].to_numpy(), s["date"].to_numpy(), n_boot=2000)))


def main():
    h = fit_horses()
    assert h["date"].max() <= pd.Timestamp(FIT_END)
    print(f"選ぶ期間: {h['date'].min():%Y-%m-%d}〜{h['date'].max():%Y-%m-%d} {h['race_id'].nunique()}R")
    print("== 順位別（全レース）")
    for k in range(1, 6):
        show(h, h["rk"] == k, f"rk={k}")
    top = h[h["rk"] == 1]
    print("== 1位の qn の分位ごと")
    for lo_, hi_ in [(0, .5), (.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, 2)]:
        show(h, (h["rk"] == 1) & (h["qn"] >= lo_) & (h["qn"] < hi_), f"rk1 qn∈[{lo_},{hi_})")
    print("== 1位の pw ごと")
    for lo_, hi_ in [(0, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .6), (.6, 1.1)]:
        show(h, (h["rk"] == 1) & (h["pw"] >= lo_) & (h["pw"] < hi_), f"rk1 pw∈[{lo_},{hi_})")
    print("== 1位の gap ごと")
    for lo_, hi_ in [(0, .25), (.25, .5), (.5, .75), (.75, 1.0), (1.0, 1.5), (1.5, 9)]:
        show(h, (h["rk"] == 1) & (h["gap"] >= lo_) & (h["gap"] < hi_), f"rk1 gap∈[{lo_},{hi_})")
    print("== 頭数ごと（rk1）")
    for lo_, hi_ in [(5, 9), (9, 12), (12, 15), (15, 19)]:
        show(h, (h["rk"] == 1) & (h["fs"] >= lo_) & (h["fs"] < hi_), f"rk1 fs∈[{lo_},{hi_})")
    print("== 馬の qn 閾値（順位を問わない）")
    for t in [.6, .7, .8, .85, .9]:
        show(h, h["qn"] >= t, f"qn≥{t}")
    print("== 年別（rk1 qn≥0.8）")
    for y in [2021, 2022, 2023]:
        show(h, (h["rk"] == 1) & (h["qn"] >= .8) & (h["date"].dt.year == y), f"{y}")
    print("== 年別（rk1 pw≥0.4）")
    for y in [2021, 2022, 2023]:
        show(h, (h["rk"] == 1) & (h["pw"] >= .4) & (h["date"].dt.year == y), f"{y}")


if __name__ == "__main__":
    main()
