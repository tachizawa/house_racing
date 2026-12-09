"""以前の研究の wf_nn/base（2016〜2026、学習 2011〜Y−2・早期終了 Y−1、行は今の表）に、前向きの閾値の手順を当てる。学習なし。

  python scripts/ml/nn/base_wf_rule.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nnlib as L  # noqa: E402
import old_wf_rule as O  # noqa: E402
import select_rule as S  # noqa: E402

O.WF = O.ROOT / "wf_nn/base"


def main():
    rows = pd.read_parquet(L.TABLE / "rows.parquet",
                           columns=["race_id", "race_date", "target_top3", "umaban", "has_result", "jyo_cd"])
    rows["grade_tier"] = pd.read_parquet(L.TABLE / "features.parquet", columns=["grade_tier"])["grade_tier"].to_numpy()
    allr = pd.concat([O.year_eh(rows, y, [0, 1, 2]) for y in range(2016, 2027)])
    print(f"全レース {len(allr)}  的中 {allr['hits'].mean():.3f}")
    for target in [2.0, 2.10]:
        print(f"== 目標 {target:.2f}")
        sel, ruled = [], []
        for y in range(2017, 2027):
            try:
                t, _, _ = S.choose_t(allr[allr["year"] < y], target)
            except AssertionError:
                print(f"{y} T を決められない")
                continue
            ruled.append(y)
            cur = allr[allr["year"] == y]
            s = cur[cur["eh_n"] >= t]
            if len(s) == 0:
                print(f"{y} 全体 {cur['hits'].mean():.3f} T {t:.4f}    0R（選ばれたレースなし）")
                continue
            lo, hi = S.boot_day(s)
            fs = S.fs_baseline(cur, len(s))
            print(f"{y} 全体 {cur['hits'].mean():.3f} T {t:.4f} {len(s):4d}R {len(s)/len(cur):5.1%} {s['hits'].mean():.3f} [{lo:.3f}, {hi:.3f}] "
                  f"頭数順 {fs:.3f} 差 {s['hits'].mean() - fs:+.3f}")
            sel.append(s)
        s = pd.concat(sel)
        lo, hi = S.boot_day(s)
        per = s.groupby("year")["hits"].mean()
        # 分母は T を決められた年（選ばれたレースが0の年も 2.0 未満として数える）。T を決められない年は上に出している
        print(f"合算 {len(s)}R {s['hits'].mean():.3f} [{lo:.3f}, {hi:.3f}] 2.0 以上 {(per >= 2.0).sum()}/{len(ruled)}（T を決められた年）"
              f" 最小 {per.min():.3f}（{per.idxmin()}）"
              + (f"（ほかに選ばれたレースなしの年 {[y for y in ruled if y not in per.index]}）" if len(per) < len(ruled) else "")
              + f"  G1 {int((s['gt'] == 8).sum())}R")


if __name__ == "__main__":
    main()