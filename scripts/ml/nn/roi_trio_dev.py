"""3連複の買い方を開発期間（2021-09〜2023）だけで比べる。2024 年以降は読み込み直後に捨てる。オッズは使わない。

買い方（NN の z の順位 rk で）:
  1点     上位3頭
  4頭箱   上位4頭のボックス（4点）
  1頭軸   1位を軸に 2〜5位から2頭（6点）
  2頭軸   1・2位を軸に 3〜6位（4点）

  python scripts/ml/nn/roi_trio_dev.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roi_lib as R  # noqa: E402

DEV_END = "2023-12-31"


def tickets(p, kind):
    if kind == "1点":
        return [tuple(p[:3])]
    if kind == "4頭箱":
        return list(itertools.combinations(p[:4], 3))
    if kind == "1頭軸":
        return [(p[0],) + c for c in itertools.combinations(p[1:5], 2)]
    if kind == "2頭軸":
        return [(p[0], p[1], x) for x in p[2:6]]
    raise ValueError(kind)


def main():
    h = R.horse_table()
    h = h[(h["date"] >= "2021-09-01") & (h["date"] <= DEV_END)]      # 2024 年以降を捨てる
    pay = R.Payouts()
    top1q = h[h["rk"] == 1].set_index("race_id")["qn"]
    r = h[h["rk"] <= 6].groupby("race_id").agg(date=("date", "first"), eh_n=("eh_n", "first"), fs=("fs", "first"),
                                                 picks=("umaban", list))
    r = r[r.index.isin(pay.races) & (r["picks"].str.len() >= 6)]
    r["q1"] = top1q.reindex(r.index)
    recs = []
    for rid, x in r.iterrows():
        for k in ["1点", "4頭箱", "1頭軸", "2頭軸"]:
            c = v = 0.0
            for t in tickets(x["picks"], k):
                cc, vv = pay.ticket(rid, "3連複", t)
                c += cc
                v += vv
            recs.append((rid, x["date"], x["eh_n"], x["fs"], x["q1"], k, c, v))
    tk = pd.DataFrame(recs, columns=["race_id", "date", "eh_n", "fs", "q1", "kind", "cost", "ret"])
    print(f"開発 {tk['date'].min():%Y-%m-%d}〜{tk['date'].max():%Y-%m-%d} {tk['race_id'].nunique()}R")
    for k in ["1点", "4頭箱", "1頭軸", "2頭軸"]:
        s = tk[tk["kind"] == k]
        print(f"== {k}")
        for lab, m in [("全レース", s["eh_n"] > -1), ("eh_n≥1.8", s["eh_n"] >= 1.8), ("eh_n≥1.9", s["eh_n"] >= 1.9),
                       ("eh_n≥2.0", s["eh_n"] >= 2.0), ("eh_n≥2.1", s["eh_n"] >= 2.1), ("q1≥0.8", s["q1"] >= 0.8),
                       ("eh_n≥2.0 2022", (s["eh_n"] >= 2.0) & (s["date"].dt.year == 2022)),
                       ("eh_n≥2.0 2023", (s["eh_n"] >= 2.0) & (s["date"].dt.year == 2023))]:
            x = s[m]
            d = R.roi_ci(x["cost"].to_numpy(float), x["ret"].to_numpy(float), x["date"].to_numpy(), n_boot=1000)
            print(f"  {lab:16s} {x['race_id'].nunique():5d}R " + R.fmt(d))


if __name__ == "__main__":
    main()
