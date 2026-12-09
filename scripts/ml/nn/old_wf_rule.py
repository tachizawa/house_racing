"""別の20年での安定性: 2026-11-23 の研究のウォークフォワードの NN（nn40seq、1996〜2015）の点数から eh_n を作り、
前向きの閾値（Y より前の年だけで目標 2.00 の T を決める）で年ごとに選んだレースの的中数を見る。学習はしない。

  python scripts/ml/nn/old_wf_rule.py [--target 2.0] [--seeds 0,1,2]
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


def year_eh(rows: pd.DataFrame, y: int, seeds) -> pd.DataFrame:
    ps = []
    for k in seeds:
        d = pd.read_parquet(WF / f"Y{y}_seed{k}.parquet")
        ps.append(d[d["variant"] == "global"].set_index("row")["score"].sort_index())
    idx = ps[0].index
    for p in ps[1:]:
        assert p.index.equals(idx), "種ごとの行がそろっていない"
    r = rows.loc[idx]
    rid = r["race_id"].to_numpy()
    z = sum((p - p.groupby(rid).transform("mean")) / p.groupby(rid).transform("std").replace(0, 1) for p in ps) / len(ps)
    q = sum(1 / (1 + np.exp(-(p + np.log(3 / 11)))) for p in ps) / len(ps)
    df = pd.DataFrame({"race": rid, "z": z.to_numpy(), "q": q.to_numpy(),
                       "t": r["target_top3"].fillna(0).to_numpy(), "u": r["umaban"].astype(str).to_numpy(),
                       "has": r["has_result"].to_numpy()})
    # 結果の無い馬しかいないレースは除く（評価の対象外）
    ok = df.groupby("race")["has"].transform("any")
    df = df[ok]
    df["qn"] = df["q"] * 3 / df.groupby("race")["q"].transform("sum")
    df = df.sort_values(["race", "z", "u"], ascending=[True, False, True], kind="mergesort")
    top = df[df.groupby("race").cumcount() < 3]
    out = pd.DataFrame({"hits": top.groupby("race")["t"].sum(), "eh_n": top.groupby("race")["qn"].sum()})
    out["date"] = rows.groupby("race_id")["race_date"].first().reindex(out.index)
    out["fs"] = df.groupby("race").size().reindex(out.index)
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
