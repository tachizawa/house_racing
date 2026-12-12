"""回収率の検証の共通部品（2019〜2026-12-06 の NN の学習外の予測 × 確定の払戻）。学習なし。

予測（種0〜2 の平均。どれも、その期間を学習・early stopping に使っていない）:
  2019〜2024  data/ml/explore/nn/runs/wf<Y>/seed[0-2]_global_test   （学習 〜Y-2、early stopping Y-1）
  2025        data/ml/explore/nn/runs/ft_final/seed[0-2]_global_2025 （学習 〜2023、early stopping 2024）
  2026        同 global_2026（01-04〜10-18）と global_late（区間は 10-19〜11-08、レースがあるのは 10-24〜11-01）
  11-07〜     data/ml/explore/nn_fwd/runs/fwd_ft_final/seed[0-2]_global_fwd（11-07〜12-06）
障害戦は予測の表に無い（平地だけ）。
払戻: data/market の CURRENT（2021-09〜2026-09）と data/_fwd_market の最新の版（09-19〜12-06。重なるレースは元の版）。

返還（取消・除外。payout_races.csv の henkan_umaban）: 返還された馬を含む券は購入額 0・払戻 0（買わなかったのと同じ）。
特払・不成立は手元の版に無い（あれば止まる）。
回収率の区間は開催日ごとにまとめたブートストラップ（既定 10,000 回）。併せて開催日クラスタの標準誤差で 平均 − 2SE も出す。
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nnlib as L  # noqa: E402

ROOT = L.ROOT
MAIN = ROOT / "data/ml/explore/nn"
FWD = ROOT / "data/ml/explore/nn_fwd"
MK = ROOT / "data/market"
FWD_MK = ROOT / "data/_fwd_market"
PAYOUT_KUBUN = ("2", "1")

SOURCES = ([(MAIN, f"runs/wf{y}", "test", str(y)) for y in range(2019, 2025)]
           + [(MAIN, "runs/ft_final", "2025", "2025"), (MAIN, "runs/ft_final", "2026", "2026"),
              (MAIN, "runs/ft_final", "late", "2026late"), (FWD, "runs/fwd_ft_final", "fwd", "2026fwd")])
PRE_SOURCES = ([(MAIN, f"runs/wfp{y}", "test", str(y)) for y in range(2019, 2025)]
               + [(MAIN, "runs/ftp_final", "2025", "2025"), (MAIN, "runs/ftp_final", "2026", "2026"),
                  (MAIN, "runs/ftp_final", "late", "2026late"), (FWD, "runs/fwd_ftp_final", "fwd", "2026fwd")])


def horse_table(preday: bool = False) -> pd.DataFrame:
    """馬ごとの表: race_id, date, umaban, 種平均のレース内標準化スコア z, P(3着以内) q（BCE 頭）と正規化 qn,
    勝率 pw（種ごとの softmax の平均）, レース内の順位 rk（z の降順、同点は馬番）, レースの eh_n（上位3頭の qn の和）, 結果。"""
    out = []
    for table, run, period, label in (PRE_SOURCES if preday else SOURCES):
        rows = pd.read_parquet(table / "rows.parquet",
                               columns=["race_id", "race_date", "umaban", "target_top3", "result_rank", "has_result", "field_size"])
        files = sorted((table / run).glob(f"seed[0-2]_global_{period}.parquet"))
        assert len(files) == 3, (run, period, files)
        ps = [pd.read_parquet(f).set_index("row")["score"] for f in files]
        idx = ps[0].index
        assert all(p.index.equals(idx) for p in ps)
        r = rows.loc[idx]
        rid = r["race_id"].to_numpy()
        z = sum((p - p.groupby(rid).transform("mean")) / p.groupby(rid).transform("std").replace(0, 1) for p in ps) / 3
        q = sum(1 / (1 + np.exp(-(p + np.log(3 / 11)))) for p in ps) / 3
        pw = sum(np.exp(p - p.groupby(rid).transform("max")) / np.exp(p - p.groupby(rid).transform("max")).groupby(rid).transform("sum")
                 for p in ps) / 3
        d = pd.DataFrame({"race_id": rid, "date": pd.to_datetime(r["race_date"]).to_numpy(), "umaban": r["umaban"].astype(str).to_numpy(),
                          "z": z.to_numpy(), "q": q.to_numpy(), "pw": pw.to_numpy(), "t3": r["target_top3"].fillna(0).to_numpy(),
                          "rank": r["result_rank"].to_numpy(), "src": label})
        out.append(d)
    h = pd.concat(out, ignore_index=True)
    # 同じレースが2つの期間に入っていたら前の期間を使う（期間は重ならないはず）
    first_src = h.groupby("race_id")["src"].first()
    h = h[h["src"].to_numpy() == first_src.reindex(h["race_id"]).to_numpy()]
    assert not h.duplicated(["race_id", "umaban"]).any()
    h["qn"] = h["q"] * 3 / h.groupby("race_id")["q"].transform("sum")
    h = h.sort_values(["race_id", "z", "umaban"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True)
    h["rk"] = h.groupby("race_id").cumcount() + 1
    h["fs"] = h.groupby("race_id")["umaban"].transform("size")
    h["eh_n"] = h["qn"].where(h["rk"] <= 3, 0).groupby(h["race_id"]).transform("sum")
    return h


def market_versions() -> list[str]:
    """読む払戻の版（data/market の CURRENT と data/_fwd_market の最新の版）。実行の記録に残す。"""
    fwd = sorted(p.name for p in (FWD_MK / "versions").iterdir() if p.is_dir())[-1:]
    return [f"market/{(MK / 'CURRENT').read_text().strip()}"] + [f"_fwd_market/{v}" for v in fwd]


def _read_market(name: str, cols: list[str]) -> pd.DataFrame:
    ver = (MK / "CURRENT").read_text().strip()
    paths = [MK / "versions" / ver / name] + sorted((FWD_MK / "versions").glob(f"*/{name}"))[-1:]
    out = []
    for p in paths:
        d = pd.read_csv(p, dtype=str, usecols=cols + ["data_kubun"])
        kubun = sorted(d["data_kubun"].dropna().unique())
        assert len(kubun) == 1 and kubun[0] in PAYOUT_KUBUN, f"{p}: データ区分 {kubun}"
        out.append(d if not out else d[~d["race_id"].isin(set(out[0]["race_id"]))])
    return pd.concat(out, ignore_index=True)


class Payouts:
    BT = {"単勝": "tansyo", "複勝": "fukusyo", "ワイド": "wide", "馬連": "umaren", "3連複": "sanrenpuku", "3連単": "sanrentan"}

    def __init__(self):
        pay = _read_market("payouts.csv", ["race_id", "bet_type", "combination", "payout_yen"])
        assert pay["combination"].notna().all()
        assert not pay.duplicated(["race_id", "bet_type", "combination"]).any()
        pay["payout_yen"] = pd.to_numeric(pay["payout_yen"], errors="raise")
        self.pay = {(a, b, c): v for a, b, c, v in pay[["race_id", "bet_type", "combination", "payout_yen"]].itertuples(index=False)}
        pr = _read_market("payout_races.csv", ["race_id", "fuseiritu", "tokubarai", "henkan_umaban"]).set_index("race_id")
        assert not pr[["fuseiritu", "tokubarai"]].notna().any().any(), "特払・不成立がある（未対応）"
        self.races = set(pr.index)
        self.henkan = {k: set(v.split(";")) for k, v in pr["henkan_umaban"].dropna().items()}

    def ticket(self, race_id: str, kind: str, horses: tuple[str, ...]) -> tuple[float, float]:
        """1点 100円の (購入額, 払戻)。返還馬を含む券は (0, 0)。"""
        if set(horses) & self.henkan.get(race_id, set()):
            return 0.0, 0.0
        comb = "-".join(horses if kind in ("単勝", "複勝", "3連単", "馬単") else sorted(horses))
        return 100.0, float(self.pay.get((race_id, self.BT[kind], comb), 0.0))


def box(picks, kind):
    if kind in ("単勝", "複勝"):
        return [(p,) for p in picks]
    if kind in ("ワイド", "馬連"):
        return list(itertools.combinations(picks, 2))
    if kind == "3連複":
        return [tuple(picks[:3])]
    if kind == "3連単":
        return list(itertools.permutations(picks, 3))
    raise ValueError(kind)


def roi_ci(cost: np.ndarray, ret: np.ndarray, days: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    """回収率と開催日クラスタのブートストラップ 95% 区間、クラスタ SE による 平均 − 2SE。"""
    keep = cost > 0
    cost, ret, days = cost[keep], ret[keep], days[keep]
    if cost.sum() == 0:
        return {"n": 0}
    uniq, inv = np.unique(days, return_inverse=True)
    c = np.bincount(inv, cost)
    r = np.bincount(inv, ret)
    roi = r.sum() / c.sum()
    rng = np.random.default_rng(seed)
    G = len(uniq)
    b = []
    for _ in range(0, n_boot, 1000):
        idx = rng.integers(0, G, (1000, G))
        b.append(r[idx].sum(1) / c[idx].sum(1))
    b = np.concatenate(b)[:n_boot]
    lo, hi = np.percentile(b, [2.5, 97.5])
    # 比推定量の線形化による SE（クラスタ = 開催日）
    e = r - roi * c
    se = np.sqrt(G / (G - 1) * (e ** 2).sum()) / c.sum()
    return {"n": int(keep.sum()), "days": G, "roi": roi, "lo": lo, "hi": hi, "m2se": roi - 2 * se, "se": se,
            "hit": float((ret > 0).mean())}


def fmt(d: dict) -> str:
    if d.get("n", 0) == 0:
        return "—"
    return (f"{d['roi']:.1%} [{d['lo']:.1%}, {d['hi']:.1%}] −2SE {d['m2se']:.1%} "
            f"（{d['n']}点 {d['days']}日 的中 {d['hit']:.0%}）")
