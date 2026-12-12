"""別の20年での安定性: 2026-11-23 の研究のウォークフォワードの NN（nn40seq、1996〜2015）の点数から eh_n を作り、
前向きの閾値（Y より前の年だけで目標 2.00 の T を決める）で年ごとに選んだレースの的中数を見る。学習はしない。

  python scripts/ml/nn/old_wf_rule.py [--target 2.0] [--seeds 0,1,2]

入力 data/ml/explore/g1/wf_nn/<name>/Y<年>_seed<k>.parquet（列 variant / row / score。row は table40 の行番号）は、
ブランチ worktree-g1-venue-study の scripts/ml/g1/wf_nn.py（--name nn40seq。base_wf_rule.py が読む base も同じ）が書いた。
このブランチには入れていない。eh_n の出し方は select_rule.eh_from_scores と共通。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_rule as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[3] / "data/ml/explore/g1"
WF = ROOT / "wf_nn/nn40seq"


def _has_result_race(df: pd.DataFrame, r: pd.DataFrame) -> np.ndarray:
    """結果の無い馬しかいないレースは除く（評価の対象外）。"""
    return pd.Series(r["has_result"].to_numpy(), index=df.index).groupby(df["race"]).transform("any").to_numpy()


def year_eh(rows: pd.DataFrame, y: int, seeds) -> pd.DataFrame:
    ps = []
    for k in seeds:
        d = pd.read_parquet(WF / f"Y{y}_seed{k}.parquet")
        ps.append(d[d["variant"] == "global"].set_index("row")["score"].sort_index())
    # 上位3頭は常に z の順（この系統の結果はその並べ方で出した。KEIBA_RANK_BY に左右されない）
    out = S.eh_from_scores(ps, rows, keep_race=_has_result_race, rank_by="z")
    out["year"] = y
    out["jyo"] = rows.groupby("race_id")["jyo_cd"].first().reindex(out.index)
    out["gt"] = rows.groupby("race_id")["grade_tier"].first().reindex(out.index)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=2.0)
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    rows = pd.read_parquet(ROOT / "table40/rows.parquet",
                           columns=["race_id", "race_date", "target_top3", "umaban", "has_result", "jyo_cd"])
    rows["grade_tier"] = pd.read_parquet(ROOT / "table40/features.parquet", columns=["grade_tier"])["grade_tier"].to_numpy()
    allr = pd.concat([year_eh(rows, y, seeds) for y in range(1996, 2016)])
    print(f"全レース {len(allr)}  的中 {allr['hits'].mean():.3f}  eh_n 平均 {allr['eh_n'].mean():.3f}")
    print("年   全体   T(前の年)  選んだR  割合   的中  [95%]   頭数順  差")
    sel = []
    for y in range(2001, 2016):
        past = allr[allr["year"] < y]
        t, k, cov = S.choose_t(past, a.target)
        cur = allr[allr["year"] == y]
        s = cur[cur["eh_n"] >= t]
        lo, hi = S.boot_day(s)
        fs = S.fs_baseline(cur, len(s)) if len(s) else np.nan
        print(f"{y} {cur['hits'].mean():.3f} {t:.4f} {len(s):5d} {len(s)/len(cur):6.1%} {s['hits'].mean():.3f} "
              f"[{lo:.3f}, {hi:.3f}] {fs:.3f} {s['hits'].mean()-fs:+.3f}")
        sel.append(s)
    s = pd.concat(sel)
    lo, hi = S.boot_day(s)
    per = pd.Series({y: g["hits"].mean() for y, g in s.groupby("year")})
    print(f"合算 {len(s)}R  {s['hits'].mean():.3f} [{lo:.3f}, {hi:.3f}]  2.0 以上の年 {(per >= 2.0).sum()}/15  "
          f"最小 {per.min():.3f}（{per.idxmin()}）")
    # 頭数順の基準（年ごとに同数）を合算
    fsw = sum(S.fs_baseline(allr[allr['year'] == y], int((s['year'] == y).sum())) * (s['year'] == y).sum()
              for y in range(2001, 2016) if (s['year'] == y).sum()) / len(s)
    for name, m in [("東京", s["jyo"] == "05"), ("京都", s["jyo"] == "08"), ("その他", ~s["jyo"].isin(["05", "08"]))]:
        lo2, hi2 = S.boot_day(s[m])
        print(f"  {name} {m.sum()}R {s[m]['hits'].mean():.3f} [{lo2:.3f}, {hi2:.3f}]")
    g1 = allr[(allr["year"] >= 2001) & (allr["gt"] == 8)]
    print(f"  G1 {int((s['gt'] == 8).sum())}/{len(g1)}R 選ばれた（G1 の eh_n 最大 {g1['eh_n'].max():.3f}）")
    print(f"頭数順の基準（年ごとに同数） {fsw:.3f}  差 {s['hits'].mean()-fsw:+.3f}")


if __name__ == "__main__":
    main()
