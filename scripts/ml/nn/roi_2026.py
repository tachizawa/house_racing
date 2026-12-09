"""選ぶ規則で選んだレースを、NN の上位3頭で買ったときの回収率（2026-01-04〜払戻のある最後の日）。学習なし。

買い方（1レースあたり）: 単勝 1位の1点 / 複勝 上位3頭 3点 / ワイド 3頭ボックス 3点 / 馬連 3頭ボックス 3点 / 3連複 1点 / 3連単 3頭ボックス 6点。各 100円。
払戻は確定（data/market の CURRENT の payouts.csv、100円あたり）。同着で組が複数あるときは当たった組の払戻をすべて足す。
上位3頭は select_rule.race_eh の picks（eh_n・的中数と同じ並べ方）。閾値は select_rule.thresholds()。
払戻の版は1つのデータ区分だけ・同じ組の行は1つだけであること、対象のレースに特払・不成立が無く、
選んだ馬に返還（取消・除外）が無いことを確かめる（どれかがあれば止まる。返還の計算はしていない）。
回収率の区間は開催日ごとにまとめたブートストラップ。

  python scripts/ml/nn/roi_2026.py
"""
import itertools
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
PAYOUT_KUBUN = ("2", "1")   # keiba.config.DATA_KUBUN_PAYOUT_PRIORITY（HR は 2 = 月曜 > 1）
RULES = {"馬体重あり": ("ft", "wf"), "前日条件": ("ftp", "wfp")}   # 約12% / 約5% / 約3% は目標 2.00 / 2.10 / 2.15（wf2019〜2023 で決めた閾値）


def read_market(name: str, cols: list[str]) -> pd.DataFrame:
    """払戻の版の CSV（元の版と、09-19 以降を足した data/_fwd_market の版）。

    データ区分が1つだけで、確定した払戻の区分（config.DATA_KUBUN_PAYOUT_PRIORITY の 2 / 1）であることを確かめる。"""
    ver = (MK / "CURRENT").read_text().strip()
    paths = [MK / "versions" / ver / name]
    extra = sorted((FWD_MK / "versions").glob(f"*/{name}"))
    if extra and "--no-extra" not in sys.argv:
        paths.append(extra[-1])
    out = []
    for p in paths:
        d = pd.read_csv(p, dtype=str, usecols=cols + ["data_kubun"])
        kubun = sorted(d["data_kubun"].dropna().unique())
        assert len(kubun) == 1, f"{p}: データ区分が混ざっている {kubun}（優先順位での選び方は未実装）"
        assert kubun[0] in PAYOUT_KUBUN, f"{p}: 確定した払戻のデータ区分ではない {kubun}"
        # 重なるレースは元の版を使う
        out.append(d if not out else d[~d["race_id"].isin(set(out[0]["race_id"]))])
    return pd.concat(out, ignore_index=True)


def tickets(p):
    a, b, c = p
    box2 = ["-".join(sorted(x)) for x in itertools.combinations(p, 2)]
    return {"単勝": [a], "複勝": list(p), "ワイド": box2, "馬連": box2, "3連複": ["-".join(sorted(p))],
            "3連単": ["-".join(x) for x in itertools.permutations(p, 3)]}


BT = {"単勝": "tansyo", "複勝": "fukusyo", "ワイド": "wide", "馬連": "umaren", "3連複": "sanrenpuku", "3連単": "sanrentan"}


def main():
    # 09-19 以降は data/_fwd_market の版（10〜12月を足すために別に取得。data/market の CURRENT は動かしていない）
    pay = read_market("payouts.csv", ["race_id", "bet_type", "combination", "payout_yen"])
    pay = pay[pay["combination"].notna()]
    assert not pay.duplicated(["race_id", "bet_type", "combination"]).any(), "同じ組の払戻の行が重なっている"
    pay = pay.set_index(["race_id", "bet_type", "combination"])["payout_yen"].pipe(pd.to_numeric, errors="coerce").fillna(0).sort_index()
    pay_races = set(pay.index.get_level_values(0))
    pr = read_market("payout_races.csv", ["race_id", "fuseiritu", "tokubarai", "henkan_umaban"]).set_index("race_id")
    henkan = pr["henkan_umaban"].dropna().str.split(";").to_dict()
    for label, (pre, wf) in RULES.items():
        th = S.thresholds(wf)
        t12, t5, t3 = th[2.0], th[2.10], th[2.15]
        parts_ = []
        for table, run, period in [(NN, f"{pre}_final", "2026"), (NN, f"{pre}_final", "late"), (FWD, f"fwd_{pre}_final", "fwd")]:
            S.L.TABLE = table
            S._R = None
            parts_.append(S.race_eh(f"runs/{run}/seed[0-2]_global_{period}"))
        d = pd.concat(parts_)
        assert not d.index.duplicated().any()
        # 特払・不成立は払戻の行（組番）が無いことがあるので、払戻のあるレースに絞る前に見る
        odd = pr.reindex(d.index)[["fuseiritu", "tokubarai"]].notna().any(axis=1)
        assert not odd.any(), f"特払・不成立のレースがある（未対応）: {list(d.index[odd])[:5]}"
        no_pay = d[~d.index.isin(pay_races)]
        if len(no_pay):
            print(f"  （払戻の無いレース {len(no_pay)}R を除く: {no_pay['date'].min():%m-%d}〜{no_pay['date'].max():%m-%d}）")
        d = d[d.index.isin(pay_races)]
        back = [rid for rid, p in d["picks"].items() if set(p) & set(henkan.get(rid, []))]
        assert not back, f"選んだ馬に返還がある（未対応）: {back[:5]}"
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
