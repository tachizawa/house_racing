"""今の NN の保存済みの予測で、閾値を前の年だけで決める前向きの規則（old_wf_rule.py と同じ手順）。学習はしない。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_rule as S  # noqa: E402

P = sys.argv[sys.argv.index("--prefix") + 1] if "--prefix" in sys.argv else ""   # p = 前日条件
YEARS = [(y, f"runs/wf{P}{y}/seed[0-2]_global_test") for y in range(2019, 2025)] + \
        [(2025, f"runs/ft{P}_final/seed[0-2]_global_2025"), (2026, f"runs/ft{P}_final/seed[0-2]_global_2026")]


def main():
    allr = pd.concat([S.race_eh(p).assign(year=y) for y, p in YEARS])
    root = S.L.TABLE
    S.L.TABLE = root.parent / "nn_fwd"
    S._R = None
    fwd = S.race_eh(f"runs/fwd_ft{P}_final/seed[0-2]_global_fwd")
    for target in [2.0, 2.05, 2.10, 2.15]:
        print(f"== 目標 {target:.2f}")
        sel = []
        for y in range(2020, 2027):
            try:
                t, _, _ = S.choose_t(allr[allr["year"] < y], target)
            except AssertionError:
                print(f"{y} T を決められない（前の年で最小 200R の条件を満たさない）")
                continue
            cur = allr[allr["year"] == y]
            s = cur[cur["eh_n"] >= t]
            lo, hi = S.boot_day(s)
            fs = S.fs_baseline(cur, len(s))
            print(f"{y} 全体 {cur['hits'].mean():.3f} T {t:.4f} {len(s):4d}R {len(s)/len(cur):5.1%} "
                  f"{s['hits'].mean():.3f} [{lo:.3f}, {hi:.3f}] 頭数順 {fs:.3f} 差 {s['hits'].mean()-fs:+.3f}")
            sel.append(s)
        s = pd.concat(sel)
        lo, hi = S.boot_day(s)
        per = s.groupby("year")["hits"].mean()
        print(f"合算 {len(s)}R {s['hits'].mean():.3f} [{lo:.3f}, {hi:.3f}] 2.0 以上 {(per >= 2.0).sum()}/{len(per)} 最小 {per.min():.3f}")
        t, _, _ = S.choose_t(allr, target)
        f = fwd[fwd["eh_n"] >= t]
        print(f"前向き（T {t:.4f}、2019〜2026 で決定） {len(f)}/{len(fwd)}R {f['hits'].mean() if len(f) else np.nan:.3f}")


if __name__ == "__main__":
    main()