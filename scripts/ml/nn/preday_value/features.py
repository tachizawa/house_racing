"""4年ずつ作る前日情報。各ブロック開始前6年分の履歴を含める。"""

import pandas as pd
import numpy as np


def agg(v, g, op="mean"):
    return v.groupby(g, sort=False).transform(op)


def daily(v, k, day):
    # all starts strictly before this day. k must be integer
    w = pd.DataFrame(dict(k=k, t=day, x=v.fillna(0).astype(float)))
    byday = w.groupby(["k", "t"], sort=False).x.sum()
    b = (byday.groupby(level=0, sort=False).cumsum() - byday).rename("b")
    return w.join(b, on=["k", "t"], sort=False).b.astype("float32")


def features(h, lo):
    """h は日付順の登録馬。結果は過去走参照か前日までの累積に限定する。"""
    assert h.rid.is_monotonic_increasing
    assert not h.duplicated(["day", "id"]).any()
    rid = h.rid
    day = h.day
    s = h.active.astype("float32")
    j = h.j
    inv = 1 / (h.odds + 0.045)
    p = (inv / agg(inv, rid, "sum")).fillna(0)
    a = (h.pos == 1).astype("float32")
    b = (h.pos <= 3).astype("float32")
    z = h.pos.fillna(h.n)
    f = (h.c1.fillna(h.c2).fillna(h.c3).fillna(h.c4) - 1) / (h.n - 1)
    corner = (h.c4 - 1) / (h.n - 1)
    rank = (z - 1) / (h.n - 1)
    gate = (h.u - 1) / (h.n - 1)
    surf = (h.track >= 23).astype(int) + (h.track >= 50).astype(int)
    grp = (h.venue * 1000000 + h.track * 10000 + h.dist).astype("int64")
    ids = h.id
    d = {
        c: h[c]
        for c in "rid u frame yr n sex age K region blink venue dist track cond cl spec hand".split()
    }
    d.update(
        gate=gate,
        month=day // 100 % 100,
        rnum=rid % 100,
        session=rid // 100 % 100,
        surf=surf,
        relativekg=h.K - agg(h.K, rid),
        relage=h.age - agg(h.age, rid),
        nearfence=gate**2,
        grassen=h.track.isin([23, 24]) & (h.dist.isin([1400, 1600, 1200])),
    )
    # previous start mapping. A withdrawn runner is still scored today
    lookup = (
        pd.Series(np.arange(len(h)) + 1)
        .where(s > 0)
        .groupby(ids, sort=False)
        .ffill()
        .groupby(ids, sort=False)
        .shift()
        .fillna(0)
        .astype(int)
        .to_numpy()
    )
    ix = [lookup]
    for i in range(7):
        ix.append(np.r_[0, lookup][ix[-1]])
    assert np.all(np.r_[-999, day][lookup] < day)

    def prev(x, i=0):
        return pd.Series(
            np.r_[np.float32(np.nan), np.asarray(x, dtype="float32")][ix[i]]
        )

    def hist(name, x, n=4, more=False, rel=False):
        m = pd.concat([prev(x, i) for i in range(n)], axis=1)
        d["p_" + name] = m[0]
        d["avg_" + name] = m.mean(axis=1)
        if more:
            d["p2_" + name] = m[1]
            d["best_" + name] = m.max(axis=1)
            d["sigma_" + name] = m.std(axis=1)
        if rel:
            for k in ["p_", "avg_"]:
                v = d[k + name]
                d["rel_" + k + name] = v - agg(v, rid)
                d["rank_" + k + name] = v.groupby(rid, sort=False).rank(ascending=False)

    def past(x):
        return (
            (x.fillna(0) * s).astype(float).groupby(ids, sort=False).cumsum()
            - x.fillna(0) * s
        ).astype("float32")

    d["runs"] = past(s)
    d["wins"] = past(a)
    d["places"] = past(b)
    d["experience"] = past(p)
    d["career"] = (d["places"] + 0.5) / (d["runs"] + 2)
    d["days"] = h.date - prev(h.date)
    d["days2"] = prev(h.date) - prev(h.date, 1)
    d["days4"] = h.date - prev(h.date, 3)
    d["days8"] = h.date - prev(h.date, 7)
    d["previousWeight"] = prev(h.weight.where(h.weight.between(300, 680)))
    d["load"] = h.K / d["previousWeight"]
    d["kgChange"] = h.K - prev(h.kg)
    d["blinkChange"] = h.blink - prev(h.blink)
    d["classChange"] = h.cl - prev(h.cl)
    d["distChange"] = h.dist - prev(h.dist)
    d["distRel"] = h.dist / prev(h.dist)
    d["prevN"] = prev(h.n)
    d["prevTrack"] = prev(h.track)
    d["prevGoing"] = prev(h.going)
    d["prevVenue"] = prev(h.venue)
    d["sameVenue"] = h.venue == d["prevVenue"]
    d["prevGate"] = prev(gate)
    d["gateChange"] = gate - prev(gate)
    d["sameJ"] = prev(j) == h.J
    d["sameTr"] = prev(h.tr) == h.tr
    d["surfChange"] = surf - prev(surf)
    d["changeType"] = h.track - prev(h.track)
    d["jPast"] = sum((prev(j, i) == h.J).astype(int) for i in range(8))
    last = h.finish.where(h.finish.between(28, 50))
    relfinish = (agg(last, rid) - last).clip(-3, 3)
    time = h.sec.where(h.sec > h.dist / 21)
    delay = (time - agg(time, rid, "min")).clip(0, 6)
    perf = (agg(time, rid, "median") - time).clip(-4, 4)
    early = time - last
    rearly = (agg(early, rid, "median") - early).clip(-3, 3)
    ep = 1 - rank
    d["priorWin"] = prev(a)
    d["priorPlace"] = prev(b)
    d["priorLead"] = prev(f == 0)
    d["priorPos"] = prev(z)
    d["priorMargin"] = prev(h.gap)
    d["priorPop"] = prev(h["pop"])
    d["priorOdds"] = prev(h.odds)
    d["prevFav"] = prev(h["pop"] == 1)
    d["priorStatus"] = prev(h.abnormal)
    d["frontShare"] = past(f < 0.15) / (d["runs"] + 1)
    d["breakSpeed"] = prev(rearly)
    d["changeLead"] = prev(corner - f)
    d["priorPace"] = prev(h["first"] - h["last"])
    d["priorFast"] = prev(last.groupby(rid, sort=False).rank())
    d["priorDelta"] = prev(h.delta)
    for name, x in [
        ("grade", h.cl),
        ("pace", 1 - f),
        ("corner", 1 - corner),
        ("kick", relfinish),
        ("position", ep),
        ("early", rearly),
        ("time", perf),
        ("gap", -delay),
        ("prob", p),
        ("market", -np.log(h.odds)),
        ("rate", p * h.n),
        ("loyalty", h["pop"] - z),
        ("gain", corner - rank),
        ("late", f - rank),
        ("speed", h.dist / time),
        ("course", gate),
        ("size", h.weight.where(h.weight.between(300, 680))),
    ]:
        hist(
            name,
            x,
            more=name in ["market", "prob", "gap", "pace", "position", "time", "kick"],
            rel=name in ["market", "time", "kick", "pace", "position", "prob"],
        )
    # historical going, track/day and running-style effects
    for name, k in [("surf", surf), ("venue", h.venue), ("trip", h.dist)]:
        count = sum((prev(k, i) == k).astype("float32") for i in range(8))
        d[name + "N"] = count
        for tag, q in [("strength", p), ("finish", ep)]:
            v = sum(prev(q, i).where(prev(k, i) == k, 0) for i in range(8))
            d[name + tag] = v / (count + 0.5)
    # all identities at actual prior start. for new jockey use prior record of declared jockey
    d["hasLed"] = prev(f < 0.12)
    d["isEarly"] = d["avg_pace"].fillna(0.5) > 0.72
    d["paceCount"] = agg(d["isEarly"].astype(int), rid, "sum")
    d["press"] = agg(d["avg_pace"], rid)
    d["unknown"] = agg(d["runs"].eq(0).astype(int), rid, "sum")
    d["outside"] = d["avg_pace"] * gate
    d["lone"] = d["avg_pace"] - d["press"]
    d["ew"] = d["lone"] * d["paceCount"]
    d["longbreak"] = (d["days"] > 84).astype(int)
    d["east"] = ((h.region == 1) & h.venue.isin([7, 8, 9, 10])) | (
        (h.region == 2) & h.venue.isin([3, 4, 5, 6])
    )

    # Build historical change statistics with prior-day cutoff and declared identity.
    for name, k, k0, shrink in [
        ("j", j, h.J, 120),
        ("tr", h.tr, h.tr, 100),
        ("team", h.tr * 10000 + j, h.tr * 10000 + h.J, 15),
        ("g", grp * 10 + (gate * 4).astype(int), None, 250),
        ("post", surf * 1000 + (h.dist // 400) * 100 + h.u, None, 500),
    ]:
        k = k.astype("int64")
        if k0 is None:
            k0 = k
        k0 = k0.astype("int64")
        idx = np.flatnonzero(k != k0)
        keys = pd.concat([k, k0.iloc[idx]], ignore_index=True)
        days = pd.concat([day, day.iloc[idx]], ignore_index=True)
        order = np.argsort(days.to_numpy(), kind="stable")
        take = np.arange(len(h))
        take[idx] = len(h) + np.arange(len(idx))

        def calc(val):
            val = pd.Series(np.r_[val, np.zeros(len(idx))])
            vals = daily(
                val.iloc[order].reset_index(drop=True),
                keys.iloc[order].reset_index(drop=True),
                days.iloc[order].reset_index(drop=True),
            )
            return pd.Series(vals.to_numpy()[np.argsort(order)[take]])

        cnt = calc(s)
        prob = calc(p)
        win = calc(a)
        plc = calc(b)
        d[name + "_n"] = cnt
        d[name + "_win"] = (win + 0.075 * shrink) / (cnt + shrink)
        d[name + "_place"] = (plc + 0.225 * shrink) / (cnt + shrink)
        d[name + "_public"] = (prob + 0.075 * shrink) / (cnt + shrink)
        d[name + "_alpha"] = (win - prob) / (prob + 0.075 * shrink)
        d[name + "_rel"] = d[name + "_place"] - agg(d[name + "_place"], rid)
        if name == "j":
            d["jdelta"] = d["j_place"] - prev(d["j_place"])
            d["jRank"] = d["j_place"].groupby(rid, sort=False).rank(ascending=False)
            d["jSupport"] = d["j_public"] - agg(d["j_public"], rid)

    mask = h.yr >= lo
    frame = pd.DataFrame(
        {k: v[mask].astype("float32" if k != "rid" else "int64") for k, v in d.items()}
    )
    return frame


def block(folder, lo):
    h = pd.read_parquet(
        folder / "all.pq",
        filters=[("yr", ">=", max(lo - 6, 1986)), ("yr", "<=", min(lo + 3, 2026))],
    ).reset_index(drop=True)
    frame = features(h, lo)
    frame.to_parquet(folder / f"x{lo}.pq", index=False)
    print(lo, frame.shape, flush=True)
