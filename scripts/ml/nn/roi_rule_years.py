"""既存の選ぶ規則（eh_n ≥ T、select_rule.json）で選んだレースの回収率を、払戻のある全期間（2021-09〜2026-12-06）で期間別に出す。学習なし。

  python scripts/ml/nn/roi_rule_years.py [--preday]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roi_lib as R  # noqa: E402
import select_rule as S  # noqa: E402

PERIODS = [("2021-09〜2023（T を決めた年）", "2021-09-01", "2023-12-31"), ("2024〜2025", "2024-01-01", "2025-12-31"),
           ("2026", "2026-01-01", "2026-12-31"), ("2024〜2026", "2024-01-01", "2026-12-31")]
BETS = [("複勝 上位3", "複勝", 3), ("複勝 1位", "複勝", 1), ("ワイド 3頭箱", "ワイド", 3), ("単勝 1位", "単勝", 1)]


def main():
    preday = "--preday" in sys.argv
    h = R.horse_table(preday)
    pay = R.Payouts()
    th = S.thresholds("wfp" if preday else "wf")
    races = h[h["rk"] <= 3].groupby("race_id").agg(date=("date", "first"), eh_n=("eh_n", "first"),
                                                     picks=("umaban", list))
    races = races[races.index.isin(pay.races)]
    print(f"払戻のあるレース {len(races)}R {races['date'].min():%Y-%m-%d}〜{races['date'].max():%Y-%m-%d}")
    recs = []
    for rid, r in races.iterrows():
        for name, kind, k in BETS:
            for t in R.box(r["picks"][:k], kind):
                c, v = pay.ticket(rid, kind, t)
                recs.append((rid, r["date"], r["eh_n"], name, c, v))
    tk = pd.DataFrame(recs, columns=["race_id", "date", "eh_n", "bet", "cost", "ret"])
    print(f"返還で買わなかった券 {int((tk['cost'] == 0).sum())} 点")
    for pname, a, b in PERIODS:
        print(f"== {pname}")
        pm = (tk["date"] >= a) & (tk["date"] <= b)
        for lab, t in [("全レース", -1), ("約12%", th[2.0]), ("約5%", th[2.10])]:
            s = tk[pm & (tk["eh_n"] >= t)]
            nr = s["race_id"].nunique()
            print(f"  {lab} {nr}R")
            for name, _, _ in BETS:
                x = s[s["bet"] == name]
                print(f"    {name:10s} " + R.fmt(R.roi_ci(x["cost"].to_numpy(), x["ret"].to_numpy(), x["date"].to_numpy())))


if __name__ == "__main__":
    main()
