"""主規則を固定する前の確認（選ぶ期間 2021-09〜2023 の回収率と、テスト期間 2024〜2026 の点数だけ。テスト期間の払戻・着順は読まない）。

  python scripts/ml/nn/roi_prefreeze_checks.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roi_lib as R  # noqa: E402
import roi_explore_fit as E  # noqa: E402

TS = [0.75, 0.78, 0.80, 0.82, 0.85, 0.88, 0.90]


def main():
    # 1. テスト期間の点数（予測だけ。払戻・着順の列は落としてから数える）
    h_all = R.horse_table().drop(columns=["t3", "rank"])
    pay = R.Payouts()
    test = h_all[(h_all["date"] >= "2024-01-01") & h_all["race_id"].isin(pay.races) & (h_all["fs"] >= 5)]
    fit_n = h_all[(h_all["date"] <= "2023-12-31") & h_all["race_id"].isin(pay.races) & (h_all["fs"] >= 5)]
    print(f"テスト期間 {test['race_id'].nunique()}R / 選ぶ期間 {fit_n['race_id'].nunique()}R")
    # 返還の突き合わせ（表の馬が返還された件数）
    m = sum(1 for r, u in zip(h_all["race_id"], h_all["umaban"]) if u in pay.henkan.get(r, ()))
    print(f"表の馬のうち返還された馬: {m} 頭（返還のあるレース {len(pay.henkan)}R）")

    h = E.fit_horses()
    h = h[h["fs"] >= 5]
    print("\n閾値 | 選ぶ期間（全体 / 7頭以下 / 8頭以上 / 2022 / 2023） | テスト期間の点数（全体 / 8頭以上）")
    for t in TS:
        s = h[h["qn"] >= t]
        parts = []
        for lab, mm in [("全体", np.ones(len(s), bool)), ("≤7頭", s["fs"] <= 7), ("≥8頭", s["fs"] >= 8),
                        ("2022", s["date"].dt.year == 2022), ("2023", s["date"].dt.year == 2023)]:
            x = s[mm]
            d = R.roi_ci(x["cost"].to_numpy(), x["ret"].to_numpy(), x["date"].to_numpy(), n_boot=2000)
            parts.append(f"{lab} {d['roi']:.1%}±{2 * d['se']:.1%}({d['n']})" if d.get("n") else f"{lab} —")
        nt = int((test["qn"] >= t).sum())
        nt8 = int(((test["qn"] >= t) & (test["fs"] >= 8)).sum())
        print(f"qn≥{t:.2f} | " + " / ".join(parts) + f" | テスト {nt}点 / ≥8頭 {nt8}点")


if __name__ == "__main__":
    main()
