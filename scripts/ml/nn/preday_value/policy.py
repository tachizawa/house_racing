"""前日予想の作成と盲検の精算。買い目は予測データだけで確定する。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def probabilities(logits, rid):
    weight = pd.Series(np.exp(np.asarray(logits, dtype=np.float64)))
    total = weight.groupby(np.asarray(rid), sort=False).transform("sum")
    return (weight / total).to_numpy()


def ensemble(folder: Path, year: int):
    """種ごとに3時点の平均を取り、目的関数ごとに4種を平均する。"""
    meta = pd.read_parquet(folder / f"histnet{year}.pq")
    estimates = []
    for task in range(3):
        avg = 0
        for i in range(4):
            with np.load(folder / f"histnet{year}_{task}_{i}.npz") as z:
                values = z["pred"]
            if values.shape != (4, len(meta), 9):
                raise ValueError("予測の行数・時点数・出力数を確認してください")
            avg += values[[0, 1, 2]].mean(axis=0) / 4
        estimates.append(avg)
    means = np.mean(estimates, axis=0)
    result = meta[["rid", "u", "n"]].astype("int64")
    result["q"] = probabilities(means[:, 0], result.rid)
    result["p"] = probabilities(means[:, 1], result.rid)
    return result


def tickets(prediction: pd.DataFrame) -> pd.DataFrame:
    """予想した勝率と支持率の比を同じ開催日の中で比べる。"""
    x = prediction[["rid", "u", "n", "q", "p"]].copy()
    x = x.sort_values(["rid", "u"], ignore_index=True)
    if x.empty or x.duplicated(["rid", "u"]).any():
        raise ValueError("入力が空、または馬番の重複")
    if not (x.n.between(2, 18) & x.u.between(1, x.n)).all():
        raise ValueError("馬番または頭数の範囲外")
    group = x.groupby("rid", sort=False)
    if not group.u.transform("size").eq(x.n).all():
        raise ValueError("取消馬を含めて全頭の予想が必要です")
    if not (
        (x[["p", "q"]] > 0).all().all() and np.allclose(group[["p", "q"]].sum(), 1)
    ):
        raise ValueError("勝率または支持率が不正です")
    x["edge"] = np.log(x.p / x.q)
    pct = x.edge.groupby(x.rid // 100000000).rank(pct=True, method="first")
    t = (pct - 0.975) / 0.025
    x["units"] = np.clip(np.rint(np.minimum(12, 75 * x.q) * (t + 0.25)), 1, 12).astype(
        int
    )
    return x.loc[t > 0, ["rid", "u", "units"]].reset_index(drop=True)


def interval(daily: pd.DataFrame) -> dict:
    """開催日を復元抽出して支出合計と払戻合計の比を計算する。"""
    active = daily.loc[daily.cost > 0].sort_index()
    n = len(active)
    if n < 2:
        raise ValueError("2開催日以上必要です")
    cost = active.cost.to_numpy(dtype=np.float64)
    paid = active.paid.to_numpy(dtype=np.float64)
    roi = paid.sum() / cost.sum()
    se = np.sqrt(n / (n - 1) * np.square(paid - roi * cost).sum()) / cost.sum()
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(50):
        ix = rng.integers(n, size=(200, n))
        samples.append(paid[ix].sum(1) / cost[ix].sum(1))
    lo, hi = np.percentile(np.concatenate(samples), [2.5, 97.5])
    return dict(
        days=n,
        cost=int(cost.sum()),
        paid=int(paid.sum()),
        roi=roi,
        lo=lo,
        hi=hi,
        m2se=roi - 2 * se,
        passed=bool(min(lo, roi - 2 * se) >= 1),
    )


def settle(picks, runners, races, payouts):
    """各馬の単勝を照合する。取消・除外・返還は支出と払戻をともにゼロにする。"""
    keys = ["rid", "u"]
    x = picks.copy()
    if x.duplicated(keys).any() or not x.units.isin(range(1, 13)).all():
        raise ValueError("購入点の重複または口数の範囲外")
    if not x.rid.isin(races.rid).all() or not races.rid.is_unique:
        raise ValueError("払戻レースが一意に対応しません")
    if races[["fuseiritu", "tokubarai"]].notna().any().any():
        raise ValueError("特払い・不成立の確認が必要です")
    if not x.rid.isin(payouts.rid).all() or not payouts.payout_yen.gt(0).all():
        raise ValueError("単勝払戻のないレースがあります")
    z = x.merge(runners, how="left", on=keys, validate="1:1")
    if z.active.isna().any():
        raise ValueError("出走馬情報がありません")
    returned = races[["rid", "henkan_umaban"]].dropna().copy()
    returned["u"] = returned.henkan_umaban.astype(str).str.split(";")
    returned = returned.explode("u").astype({"u": "int64"})
    z = z.merge(returned, how="left", on=keys, validate="1:1")
    z = z.merge(payouts, how="left", on=keys, validate="1:1")
    void = z.henkan_umaban.notna() | ~z.active
    if not z.pos.eq(1).equals(z.payout_yen.notna()) or (void & z.pos.eq(1)).any():
        raise ValueError("単勝の的中と着順が一致しません")
    z["cost"] = (z.units * 100).where(~void, 0)
    z["paid"] = z.payout_yen.fillna(0).astype("int64") * z.units
    z["day"] = z.rid // 100000000
    return z


def stats(z):
    daily = z.groupby("day")[["cost", "paid"]].sum()
    res = interval(daily)
    res.update(
        tickets=int(z.cost.gt(0).sum()),
        void=int(z.cost.eq(0).sum()),
        hits=int(z.paid.gt(0).sum()),
        races=int(z.loc[z.cost.gt(0), "rid"].nunique()),
        max_paid=int(z.paid.max()),
        trim5=(res["paid"] - int(z.paid.nlargest(5).sum())) / res["cost"],
    )
    return res


def evaluate(folder: Path, year: int, expected_hash: str):
    from .data import P, read

    path = folder / f"picks{year}.csv"
    if digest(path) != expected_hash:
        raise ValueError("買い目の SHA-256 が一致しません")
    picks = pd.read_csv(path, dtype="int64")
    if not picks.equals(tickets(ensemble(folder, year))):
        raise ValueError("予測から再現した買い目と不一致です")
    end = {2016: 2018, 2026: 2026, 2012: 2015, 2019: 2022}[year]
    if not (picks.rid // 10**12).between(year, end).all():
        raise ValueError("対象年の範囲外です")
    record = folder / f"evaluation{year}.json"
    with record.open("x", encoding="utf-8") as out:
        json.dump({"picks": expected_hash, "status": "started"}, out)
    keep = set(picks.rid)
    runners = pd.read_parquet(
        folder / "all.pq",
        columns=["rid", "u", "active", "pos"],
        filters=[("yr", ">=", year), ("yr", "<=", end)],
    )
    race_fields = "henkan_umaban fuseiritu tokubarai"
    races = pd.concat(
        [
            d[d.rid.isin(keep)]
            for d in read(P, "payout_races", race_fields, {"henkan_umaban": str})
        ]
    )
    payments = pd.concat(
        [
            d[d.rid.isin(keep) & d.bet_type.eq("tansyo")]
            for d in read(
                P, "payouts", "combination payout_yen bet_type", {"combination": str}
            )
        ]
    )
    payments["u"] = payments.combination.astype(int)
    z = settle(picks, runners, races, payments[["rid", "u", "payout_yen"]])
    result = dict(
        picks=expected_hash,
        overall=stats(z),
        years={str(i): stats(g) for i, g in z.groupby(z.day // 10000)},
    )
    z.to_parquet(folder / f"scored{year}.pq", index=False)
    record.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
