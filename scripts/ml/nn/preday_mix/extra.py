"""過去の相手関係、血統とコース別の履歴。"""

import numpy as np
import pandas as pd

from ..preday_value.features import agg, daily
from .runtime import D, check, msg


def build(lo, hi, cut=None):
    h = pd.read_parquet(
        D / "all.pq", filters=[("yr", ">=", lo - 5), ("yr", "<=", hi)]
    ).reset_index(drop=True)
    blood = pd.read_csv(
        "data/blood/versions/20260925T043102Z/pedigrees.csv",
        usecols=[
            "ketto_num",
            "birth_date",
            "sire_num",
            "dam_num",
            "dam_sire_num",
            "breeder_code",
        ],
        low_memory=False,
    )
    blood = blood.rename(columns={"ketto_num": "id"}).drop_duplicates(
        "id", keep="first"
    )
    h = h.merge(blood, on="id", how="left", validate="m:1")
    for key in ["umaren", "umatan", "sanrenpuku", "wide"]:
        h = h.merge(
            pd.read_parquet(D / f"{key}.pq"),
            how="left",
            validate="1:1",
            on=["rid", "u"],
        )
    cols = ["rid", "u", "o_qshare", "o_wshare", "o_fshare", "o_wcap", "o_qroot"]
    odds = pd.concat(
        [
            pd.read_parquet(D / f"o{y}.pq", columns=cols)
            for y in range(max(lo - 5, 2012), hi + 1)
        ]
    )
    h = h.merge(odds, on=["rid", "u"], how="left", validate="1:1")
    if cut:
        h = h[h.day <= cut].copy()
        now = h.day == cut
        assert now.any()
        h.loc[now, "active"] = ~h.loc[now, "active"]
        for c in [
            "pos",
            "odds",
            "pop",
            "gap",
            "sec",
            "finish",
            "c1",
            "c2",
            "c3",
            "c4",
            "weight",
            "delta",
            "first",
            "last",
            "abnormal",
            "going",
            "umaren",
            "umatan0",
            "umatan1",
            "sanrenpuku",
            "wide",
            "o_qshare",
            "o_wshare",
            "o_fshare",
            "o_wcap",
            "o_qroot",
        ]:
            h.loc[now, c] = np.nan
    assert h.rid.is_monotonic_increasing and not h.duplicated(["id", "day"]).any()
    out = {"rid": h.rid, "u": h.u, "yr": h.yr}
    active = h.active.astype("float64")
    rid = h.rid
    day = h.day
    surf = (h.track >= 23).astype(int) + (h.track >= 50).astype(int)
    gate = (h.u - 1) / (h.n - 1)
    code = h.venue * 1000000 + h.track * 10000 + h.dist
    win = (h.pos == 1).astype(float)
    pt = (h.pos <= 3).astype(float)
    inv = 1.0 / (h.odds + 0.045)
    p = inv / agg(inv, rid, "sum")
    prior = (
        pd.Series(np.arange(len(h)) + 1)
        .where(h.active)
        .groupby(h.id, sort=False)
        .ffill()
        .groupby(h.id, sort=False)
        .shift()
        .fillna(0)
        .astype(int)
        .to_numpy()
    )
    prev = [prior]
    for _ in range(5):
        prev.append(np.r_[0, prior][prev[-1]])
    assert np.all(np.r_[-1, day][prior] < day)

    def lag(v, j=0):
        return pd.Series(np.r_[np.nan, np.asarray(v, dtype=float)][prev[j]])

    def hist(key, v, n=4):
        vals = pd.concat([lag(v, j) for j in range(n)], axis=1)
        out["a_" + key] = vals[0]
        out["a_avg" + key] = vals.mean(1)
        out["a_best" + key] = vals.max(1)

    # ability indicators adjusted by course and day
    time = h.sec.where((h.sec > h.dist / 21) & (h.sec < h.dist / 12))
    rel = (agg(time, rid, "median") - time).clip(-4, 4)
    last = h.finish.where(h.finish.between(29, 49))
    early = time - last
    earlygain = (agg(early, rid, "median") - early).clip(-4, 4)
    gain = (agg(last, rid, "median") - last).clip(-4, 4)
    first = h.c1.fillna(h.c2).fillna(h.c3).fillna(h.c4)
    front = 1 - (first - 1) / (h.n - 1)
    fourth = 1 - (h.c4 - 1) / (h.n - 1)
    pos = 1 - (h.pos.fillna(h.n) - 1) / (h.n - 1)
    grp = day * 10000 + h.venue * 10 + surf

    def trend(v, k, weight=0):
        x = daily(v, k, day)
        n = daily(v.notna().astype(float), k, day)
        return x / (n + weight).replace(0, np.nan)

    adj = (h.cl.clip(0, 6) * 0.35 + (h.age.clip(2, 4) - 3) * 0.4) * h.dist / 1600
    base = time + agg(adj, rid)
    bias = (base - trend(base, code)).clip(-5, 5)
    speed = agg(bias, grp) - bias
    pace = bias - (last - trend(last, code))
    pace = agg(pace, grp) - agg(pace, rid)
    hist("speed", speed)
    hist("speedcl", speed + adj)
    hist("last", gain)
    hist("pace", pace)
    hist("tax", rel + pace.clip(-2, 2) * (front - 0.5))
    hist("push", fourth - front)
    hist("kick", pos - fourth)
    hist("hesitation", fourth - pos)
    hist("early", earlygain)
    pr = inv / agg(inv, rid, "sum")
    market = np.log(pr.clip(lower=1.0e-6))
    expected = agg((pr**0.55), rid, "sum")
    hist("open", expected)
    hist("oddsGrade", market + 0.5 * h.cl)
    hist("q", np.log(h.umaren))
    hist("tr", np.log(h.sanrenpuku))
    hist("wq", np.log(pr / h.umatan0))
    hist("ex", np.log(h.umatan0 / h.umatan1))
    hist("tq", np.log(h.sanrenpuku / h.umaren))
    hist("wt", np.log(h.wide / h.sanrenpuku))
    hist("lateW", np.log((pr + 0.0001) / (h.o_wshare + 0.0001)))
    hist("lateCap", np.log((pr + 0.0001) / (h.o_wcap + 0.0001)))
    hist("lateQ", np.log((h.umaren + 0.0001) / (h.o_qshare + 0.0001)))
    hist("lateRoot", np.log((h.umaren + 0.0001) / (h.o_qroot + 0.0001)))
    hist("frontBias", agg((front - 0.5) * (pos - 0.5), grp))
    hist("postBias", agg((gate - 0.5) * (pos - 0.5), grp))
    # competition strength proxy from all rivals' preceding starts
    opp = lag(rel) + lag(h.cl) * 0.35
    opp2 = lag(market) + lag(h.cl) * 0.45
    hist("rivals", agg(opp, rid))
    hist("rivals2", agg(opp2, rid))
    hist("rivals3", rel + agg(opp, rid))
    hist("rivals4", rel + agg(opp2, rid))
    hist("gofast", rel + gain * 0.3)
    out["a_birth"] = pd.to_datetime(h.birth_date, errors="coerce").dt.dayofyear
    hist("wtDay", h.weight.where(h.weight.between(300, 700)) / h.age.clip(upper=4))
    # daily aggregates. all keys at entry time use declared identities
    for name, keys, num in [
        ("sire", [h.sire_num], 200),
        ("dam", [h.dam_num], 10),
        ("ds", [h.dam_sire_num], 200),
        ("breeder", [h.breeder_code], 150),
        ("sc", [h.sire_num, surf], 100),
        ("sd", [h.sire_num, h.dist // 400], 80),
        ("tr2", [h.tr, h.age.clip(upper=4)], 50),
        ("jcourse", [h.J, code], 50),
        ("jg", [h.J, surf], 100),
        ("postcourse", [code, (gate * 5).astype(int)], 120),
        ("treg", [h.tr, h.venue], 40),
    ]:
        k = pd.Series(pd.factorize(pd.MultiIndex.from_arrays(keys), sort=False)[0])
        cnt = daily(active, k, day)
        mass = daily(p, k, day)
        wt = daily(win, k, day)
        pt3 = daily(pt, k, day)
        out["a_" + name + "Count"] = np.log1p(cnt)
        out["a_" + name + "Public"] = (mass + 0.075 * num) / (cnt + num)
        out["a_" + name + "Place"] = (pt3 + 0.22 * num) / (cnt + num)
        out["a_" + name + "Edge"] = (wt - mass) / (mass + 0.075 * num)
        out["a_" + name + "Edge3"] = (pt3 - 3 * daily(h.sanrenpuku, k, day)) / (
            3 * mass + 0.22 * num
        )
    df = pd.DataFrame(
        {k: v.astype("float32" if k != "rid" else "int64") for k, v in out.items()}
    )
    df = df[df.yr >= lo].reset_index(drop=True)
    msg(lo, df.shape, df.a_birth.notna().mean())
    return df


def main():
    frames = []
    for lo in range(2012, 2027, 3):
        check(5)
        frames.append(build(lo, lo + 2))
    pd.concat(frames, ignore_index=True).to_parquet(D / "extra.pq", index=False)
