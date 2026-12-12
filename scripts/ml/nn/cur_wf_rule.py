"""今の NN の保存済みの予測で、閾値を前の年だけで決める前向きの規則（old_wf_rule.py と同じ手順）。学習はしない。

  python scripts/ml/nn/cur_wf_rule.py [--prefix p]   # p = 前日条件（wfp<年> / ftp_final）
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_rule as S  # noqa: E402


def years(p: str) -> list[tuple[int, str]]:
    return [(y, f"runs/wf{p}{y}/seed[0-2]_global_test") for y in range(2019, 2025)] + \
        [(2025, f"runs/ft{p}_final/seed[0-2]_global_2025"), (2026, f"runs/ft{p}_final/seed[0-2]_global_2026")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="", choices=["", "p"], help="p = 前日条件")
    P = ap.parse_args().prefix
    print(f"系列: wf{P}<年> / ft{P}_final（{'前日条件' if P else '馬体重あり'}）")
    allr = pd.concat([S.race_eh(p).assign(year=y) for y, p in years(P)])
    bad = allr.groupby("year")["n_seeds"].first()
    bad = bad[bad != S.N_SEEDS]
    assert bad.empty, f"種が {S.N_SEEDS} 本でない年がある: {bad.to_dict()}"
    root = S.L.TABLE
    S.L.TABLE = root.parent / "nn_fwd"
    S._R = None
    fwd = S.race_eh(f"runs/fwd_ft{P}_final/seed[0-2]_global_fwd")
    for target in [2.0, 2.05, 2.10, 2.15]:
        print(f"== 目標 {target:.2f}")
        sel, ruled = [], []
        for y in range(2020, 2027):
            try:
                t, _, _ = S.choose_t(allr[allr["year"] < y], target)
            except AssertionError:
                print(f"{y} T を決められない（前の年で最小 200R の条件を満たさない）")
                continue
            ruled.append(y)
            cur = allr[allr["year"] == y]
            s = cur[cur["eh_n"] >= t]
            if len(s) == 0:
                print(f"{y} 全体 {cur['hits'].mean():.3f} T {t:.4f}    0R（選ばれたレースなし）")
                continue
            lo, hi = S.boot_day(s)
            fs = S.fs_baseline(cur, len(s))
            print(f"{y} 全体 {cur['hits'].mean():.3f} T {t:.4f} {len(s):4d}R {len(s)/len(cur):5.1%} "
                  f"{s['hits'].mean():.3f} [{lo:.3f}, {hi:.3f}] 頭数順 {fs:.3f} 差 {s['hits'].mean()-fs:+.3f}")
            sel.append(s)
        if not sel:
            print("合算 選ばれたレースなし")
            continue
        s = pd.concat(sel)
        lo, hi = S.boot_day(s)
        per = s.groupby("year")["hits"].mean()
        # 分母は T を決められた年（選ばれたレースが0の年も 2.0 未満として数える）
        # 最小は選ばれたレースのある年の中で出し、0R の年は別に出す（0 で埋めると「全部外れた」と区別できない）
        zero = [y for y in ruled if y not in per.index]
        print(f"合算 {len(s)}R {s['hits'].mean():.3f} [{lo:.3f}, {hi:.3f}] 2.0 以上 {(per >= 2.0).sum()}/{len(ruled)} 最小 {per.min():.3f}"
              + (f"（ほかに選ばれたレースなしの年 {zero}）" if zero else ""))
        t, _, _ = S.choose_t(allr, target)
        f = fwd[fwd["eh_n"] >= t]
        print(f"前向き（T {t:.4f}、2019〜2026 で決定） {len(f)}/{len(fwd)}R {f['hits'].mean() if len(f) else np.nan:.3f}")


if __name__ == "__main__":
    main()