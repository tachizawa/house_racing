"""選ぶ規則で選んだレースを、NN の上位3頭で買ったときの回収率（2026-01-04〜払戻のある最後の日）。学習なし。

買い方（1レースあたり）: 単勝 1位の1点 / 複勝 上位3頭 3点 / ワイド 3頭ボックス 3点 / 馬連 3頭ボックス 3点 / 3連複 1点 / 3連単 3頭ボックス 6点。各 100円。
払戻は確定（data/market の CURRENT の payouts.csv、100円あたり）。同着で組が複数あるときは当たった組の払戻をすべて足す。
回収率の区間は開催日ごとにまとめたブートストラップ。

  python scripts/ml/nn/roi_2026.py
"""
import glob
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nnlib as L  # noqa: E402
import select_rule as S  # noqa: E402

MK = Path(__file__).resolve().parents[3] / "data/market"
FWD_MK = Path(__file__).resolve().parents[3] / "data/_fwd_market"
NN = L.TABLE
FWD = L.TABLE.parent / "nn_fwd"
RULES = {"馬体重あり": ("ft", 1.7852659225463867, 1.9563, 2.0156), "前日条件": ("ftp", 1.7937591075897217, 1.9683, 2.0270)}   # 約12% / 約5% / 約3%（目標 2.15、wf2019〜2023 で決めた副の閾値）


def top3(run, period):
    files = [f for f in sorted(glob.glob(str(L.TABLE / "runs" / run / f"seed[0-2]_global_{period}.parquet")))
             if re.fullmatch(r"seed\d_global_" + period + r"\.parquet", Path(f).name)]
    ps = [pd.read_parquet(f).set_index("row")["score"].sort_index() for f in files]
    idx = ps[0].index
    for q in ps[1:]:
        assert q.index.equals(idx)
    r = S._rows().loc[idx]
    rid = r["race_id"].to_numpy()
    z = sum((q - q.groupby(rid).transform("mean")) / q.groupby(rid).transform("std").replace(0, 1) for q in ps) / len(ps)
    d = pd.DataFrame({"race": rid, "u": r["umaban"].astype(str).to_numpy(), "z": z.to_numpy()})
    d = d.sort_values(["race", "z", "u"], ascending=[True, False, True], kind="mergesort")
    d = d[d.groupby("race").cumcount() < 3]
    return d.groupby("race")["u"].apply(list)


def tickets(p):
    a, b, c = p
    box2 = ["-".join(sorted(x)) for x in itertools.combinations(p, 2)]
    return {"単勝": [a], "複勝": list(p), "ワイド": box2, "馬連": box2, "3連複": ["-".join(sorted(p))],
            "3連単": ["-".join(x) for x in itertools.permutations(p, 3)]}


BT = {"単勝": "tansyo", "複勝": "fukusyo", "ワイド": "wide", "馬連": "umaren", "3連複": "sanrenpuku", "3連単": "sanrentan"}


def main():
    ver = (MK / "CURRENT").read_text().strip()
    cols = dict(dtype={"race_id": str, "combination": str}, usecols=["race_id", "bet_type", "combination", "payout_yen"])
    pay = pd.read_csv(MK / "versions" / ver / "payouts.csv", **cols)
    # 09-19 以降は data/_fwd_market の版（10〜12月を足すために別に取得。data/market の CURRENT は動かしていない）。重なるレースは元の版を使う
    extra = sorted((FWD_MK / "versions").glob("*/payouts.csv"))
    if extra and "--no-extra" not in sys.argv:
        add = pd.read_csv(extra[-1], **cols)
        pay = pd.concat([pay, add[~add["race_id"].isin(set(pay["race_id"]))]])
    pay["payout_yen"] = pd.to_numeric(pay["payout_yen"], errors="coerce").fillna(0)
    pay = pay.groupby(["race_id", "bet_type", "combination"])["payout_yen"].sum()
    pay_races = set(pay.index.get_level_values(0))
    for label, (pre, t12, t5, t3) in RULES.items():
        parts_ = []
        for table, run, period in [(NN, f"{pre}_final", "2026"), (NN, f"{pre}_final", "late"), (FWD, f"fwd_{pre}_final", "fwd")]:
            S.L.TABLE = table
            S._R = None
            eh = S.race_eh(f"runs/{run}/seed[0-2]_global_{period}")
            parts_.append(eh.join(top3(run, period).rename("picks"), how="inner"))
        d = pd.concat(parts_)
        assert not d.index.duplicated().any()
        d = d[d.index.isin(pay_races)]
        rows = []
        for rid, r in d.iterrows():
            out = {"race": rid, "date": r["date"], "eh_n": r["eh_n"], "hits": r["hits"]}
            for k, ts in tickets(r["picks"]).items():
                ret = sum(pay.get((rid, BT[k], t), 0.0) for t in ts)
                out[k + "_cost"], out[k + "_ret"], out[k + "_hit"] = 100 * len(ts), ret, ret > 0
            rows.append(out)
        x = pd.DataFrame(rows)
        print(f"== {label}  2026-{x['date'].min():%m-%d}〜{x['date'].max():%m-%d}（払戻のある期間）全 {len(x)}R")
        for pname, pm in [("1〜9月（09-22 まで）", x["date"] <= "2026-09-22"), ("09-23 以降（今回取得）", x["date"] > "2026-09-22"), ("通年", x["date"].notna())]:
          print(f" -- {pname}")
          xx = x[pm]
          for name, m in [("全レース", np.ones(len(xx), bool)), ("規則 約12%", xx["eh_n"] >= t12), ("規則 約5%", xx["eh_n"] >= t5), ("規則 約3%", xx["eh_n"] >= t3)]:
            s = xx[m]
            days = s["date"].to_numpy()
            uniq, inv = np.unique(days, return_inverse=True)
            groups = [np.flatnonzero(inv == i) for i in range(len(uniq))]
            rng = np.random.default_rng(0)
            boots = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(1000)]
            parts = []
            for k in BT:
                c, rt = s[k + "_cost"].to_numpy(), s[k + "_ret"].to_numpy()
                roi = rt.sum() / c.sum()
                lo, hi = np.percentile([rt[b].sum() / c[b].sum() for b in boots], [2.5, 97.5])
                parts.append(f"{k} {roi:.0%} [{lo:.0%}, {hi:.0%}]（的中率 {s[k + '_hit'].mean():.0%}）")
            print(f"  {name} {len(s)}R（{len(s) / len(xx):.1%}、上位3頭の的中 {s['hits'].mean():.3f}）: " + " / ".join(parts))


if __name__ == "__main__":
    main()
