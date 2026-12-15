"""凍結した買い目を元の出走・返還・払戻ファイルだけで精算する。"""

import json

import numpy as np
import pandas as pd

from ..preday_value.data import P, R, read
from ..preday_value.policy import digest, interval, stats

KEYS = ["rid", "bet_type", "combination"]
BET_TYPES = {"wakuren", "sanrentan"}
# 2023/10/22 東京3R。9頭登録、8頭出走で枠連の払戻・確定オッズとも記録なし。
NO_FRAME = 2023102205040703


def collect(paths, name, cols, ids, dtypes=None):
    return pd.concat(
        [df[df.rid.isin(ids)] for df in read(paths, name, cols, dtypes)],
        ignore_index=True,
    )


def numbers(value):
    return set() if pd.isna(value) else {int(s) for s in value.split(";")}


def settle(picks, entries, races, payouts):
    z = picks.copy()
    if z.empty or z.duplicated(KEYS).any() or not set(z.bet_type) <= BET_TYPES:
        raise ValueError("空の買い目、重複、または対象外の券種")
    if not races.rid.is_unique or not z.rid.isin(races.rid).all():
        raise ValueError("払戻レースが一意に対応しません")
    if races[["fuseiritu", "tokubarai"]].notna().any().any():
        raise ValueError("不成立・特払いの要確認")
    if entries.duplicated(["rid", "umaban"]).any():
        raise ValueError("登録の重複")
    registration = {}
    starters = {}
    for h in entries.itertuples():
        registration.setdefault(h.rid, {})[int(h.umaban)] = int(h.wakuban)
        if h.result_ijyo_cd not in (1, 2, 3):
            starters.setdefault(h.rid, set()).add(int(h.umaban))
    refunds = {}
    for row in races.itertuples():
        horses = registration.get(row.rid, {})
        nr = starters.get(row.rid, set()) - numbers(row.henkan_umaban)
        if len(horses) != row.toroku_tosu or len(nr) != row.syusso_tosu:
            raise ValueError(f"頭数不一致 {row.rid}")
        frames = [horses[i] for i in nr]
        refunds[row.rid] = (
            horses.keys() - nr,
            frames,
            numbers(row.henkan_wakuban),
            numbers(row.henkan_dowaku),
        )
    pay = payouts[payouts.bet_type.isin(BET_TYPES)].copy()
    if not pay.payout_yen.gt(0).all():
        raise ValueError("払戻金が不正です")
    pay["combination"] = pay.combination.map(
        lambda c: "-".join(f"{int(i):02d}" for i in c.split("-"))
    )
    present = set(zip(pay.rid, pay.bet_type))
    void = []
    for rid, k, c, u in z[KEYS + ["units"]].itertuples(index=False, name=None):
        ids = tuple(map(int, c.split("-")))
        if not 1 <= u <= 150 or c != "-".join(f"{i:02d}" for i in ids):
            raise ValueError("口数または買い目の形式が不正")
        registration_numbers = registration[rid]
        scratch, frames, unused, same = refunds[rid]
        unavailable = (rid, k) not in present
        if unavailable and (rid, k) != (NO_FRAME, "wakuren"):
            raise ValueError(f"払戻表にない券種 {rid} {k}")
        if k == "sanrentan":
            if (
                len(ids) != 3
                or len(set(ids)) != 3
                or not set(ids) <= registration_numbers.keys()
                or u > 10
            ):
                raise ValueError("3連単の馬番または口数が不正")
            void.append(bool(set(ids) & scratch))
        else:
            a, b = ids
            registered = list(registration_numbers.values())
            if (
                u % 5
                or a > b
                or a not in registered
                or registered.count(b) < 1 + (a == b)
            ):
                raise ValueError("枠連の組または口数が不正")
            void.append(
                unavailable
                or a in unused
                or b in unused
                or (a == b and a in same)
                or a not in frames
                or frames.count(b) < 1 + (a == b)
            )
    z["void"] = void
    z = z.merge(pay[KEYS + ["payout_yen"]], how="left", on=KEYS, validate="1:1")
    if (z.void & z.payout_yen.notna()).any():
        raise ValueError("返還と的中の重複")
    z["cost"] = z.units * 100 * ~z.void
    z["paid"] = z.units * z.payout_yen.fillna(0).astype("int64")
    z["day"] = z.rid // 10**8
    return z


def summary(z):
    d = stats(z)
    d.pop("passed")
    a = z.groupby("day")[["cost", "paid"]].sum()
    a = a[a.cost.gt(0)]
    gain = (a.paid - a.cost).cumsum()
    by_week = pd.to_datetime(a.index.astype(str)).to_period("W-SUN")
    rng = np.random.default_rng(0)
    draws = []
    values = a.to_numpy(float)
    for _ in range(500):
        cost, paid = values[rng.integers(len(a), size=(200, len(a)))].sum(1).T
        draws.append(paid / cost)
    d.update(
        profit=d["paid"] - d["cost"],
        nominal_pass=bool(d["lo"] >= 1),
        adjusted_lo=float(np.percentile(np.concatenate(draws), 2.5 / 7)),
        week_lo=interval(a.groupby(by_week).sum())["lo"],
        month_lo=interval(a.groupby(a.index // 100).sum())["lo"],
        max_drawdown=int((gain.cummax().clip(lower=0) - gain).max()),
        positive_days=int((a.paid > a.cost).sum()),
        max_day=int(a.cost.max()),
        max_race=int(z.groupby("rid").cost.sum().max()),
    )
    return d


def evaluate(work, year, expected):
    path = work / f"picks{year}.csv"
    if digest(path) != expected:
        raise ValueError("買い目のSHA-256が不一致")
    picks = pd.read_csv(path, dtype={"rid": "int64", "units": "int64"})
    if list(picks.columns) != KEYS + ["units"] or set(picks.rid // 10**12) != set(
        range(year, year + 1 + int(year < 2026))
    ):
        raise ValueError("対象年または列が不正です")
    from .policy import predict

    if not picks.equals(predict(year)):
        raise ValueError("予測と買い目が一致しません")
    ids = set(picks.rid)
    entries = collect(
        R, "race_horses", "data_kubun umaban wakuban result_ijyo_cd", ids
    ).drop_duplicates()
    races = collect(
        P,
        "payout_races",
        "toroku_tosu syusso_tosu fuseiritu tokubarai henkan_umaban henkan_wakuban henkan_dowaku",
        ids,
        {k: str for k in ["henkan_umaban", "henkan_wakuban", "henkan_dowaku"]},
    )
    pay = collect(
        P, "payouts", "bet_type combination payout_yen", ids, {"combination": str}
    )
    z = settle(picks, entries, races, pay)
    annual = {str(y): summary(g) for y, g in z.groupby(z.day // 10000)}
    result = {
        "sha256": expected,
        "annual": annual,
        "components": {k: summary(g) for k, g in z.groupby("bet_type")},
    }
    with (work / f"evaluation{year}.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    z.groupby("day")[["cost", "paid"]].sum().to_csv(work / f"days{year}.csv")
    print(json.dumps(annual, indent=2))
