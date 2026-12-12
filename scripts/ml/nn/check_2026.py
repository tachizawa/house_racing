"""2026年だけで、上位3頭の平均的中が 2 頭になっているかを確かめる（学習なし。保存済みの予測、種0〜2）。

期間: 2026-01-04〜10-18（ft_final の 2026）＋ 10-24〜11-01（late、結果のある116R）＋ 11-02〜12-06（前向き、nn_fwd の表）。
規則: select_rule.json の T（約12%）と、目標 2.10 の T（約5%。wf2019〜2023 で決めた副の閾値）。馬体重あり・前日条件の両方。
閾値は select_rule.thresholds() から取る（ここに値を書き写さない）。

  python scripts/ml/nn/check_2026.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nnlib as L  # noqa: E402
import select_rule as S  # noqa: E402

NN = L.TABLE
FWD = L.TABLE.parent / "nn_fwd"
RULES = {"馬体重あり": ("ft", "wf"), "前日条件": ("ftp", "wfp")}   # 予測の run の接頭辞, 閾値を決めた wf の系列


def rule(label: str) -> tuple[str, float, float]:
    """(run の接頭辞, 約12% の T, 約5% の T)。"""
    pre, wf = RULES[label]
    th = S.thresholds(wf)
    return pre, th[2.0], th[2.10]


def load_2026(pre: str) -> pd.DataFrame:
    """2026年の3期間（01-04〜10-18 / 10-24〜11-01 / 11-02〜12-06）。期間が重なっていれば止まる。"""
    d = pd.concat([load(NN, f"runs/{pre}_final/seed[0-2]_global_2026").assign(part="01-04〜10-18"),
                   load(NN, f"runs/{pre}_final/seed[0-2]_global_late").assign(part="10-24〜11-01"),
                   load(FWD, f"runs/fwd_{pre}_final/seed[0-2]_global_fwd").assign(part="11-02〜12-06")])
    assert not d.index.duplicated().any(), "期間が重なっている"
    return d


def load(table, pattern):
    S.L.TABLE = table
    S._R = None
    d = S.race_eh(pattern)
    g = pd.read_parquet(table / "features.parquet", columns=["grade_tier"])["grade_tier"]
    r = pd.read_parquet(table / "rows.parquet", columns=["race_id"])
    gt = pd.Series(pd.to_numeric(g, errors="coerce").to_numpy(), index=r["race_id"]).groupby(level=0).first()
    d["gt"] = gt.reindex(d.index).to_numpy()
    d["jyo"] = d.index.str[8:10]
    return d


def line(name, s):
    if len(s) == 0:
        return f"  {name}: 0R"
    lo, hi = S.boot_day(s)
    return f"  {name}: {len(s)}R 的中 {s['hits'].mean():.3f} [{lo:.3f}, {hi:.3f}]"


def main():
    for label in RULES:
        pre, t12, t5 = rule(label)
        d = load_2026(pre)
        print(f"== {label}（種{int(d['n_seeds'].iloc[0])}本）2026年 {d['date'].min():%m-%d}〜{d['date'].max():%m-%d}")
        print(line("全レース", d))
        for p, g in d.groupby("part", sort=False):
            print(f"    {p}: {len(g)}R {g['hits'].mean():.3f}")
        for name, t in [("規則 約12%（T={:.4f}）".format(t12), t12), ("規則 約5%（T={:.4f}）".format(t5), t5)]:
            s = d[d["eh_n"] >= t]
            print(line(name, s) + f"（{len(s) / len(d):.1%}、頭数順の同数 {S.fs_baseline(d, len(s)):.3f}）")
            for p, g in s.groupby("part", sort=False):
                print(f"    {p}: {len(g)}R {g['hits'].mean():.3f}")
            mon = s.groupby(s["date"].dt.month)["hits"].agg(["size", "mean"]).round(3)
            print("    月別 " + " ".join(f"{m}月 {int(r['size'])}R {r['mean']:.2f}" for m, r in mon.iterrows()))
        for name, m in [("G1", d["gt"] == 8), ("東京", d["jyo"] == "05"), ("京都", d["jyo"] == "08")]:
            s = d[m]
            sel = s[s["eh_n"] >= t12]
            print(line(f"{name} 全レース", s) + f" / 規則 約12% で選ばれた {len(sel)}R" +
                  (f" 的中 {sel['hits'].mean():.3f}" if len(sel) else ""))


if __name__ == "__main__":
    main()
