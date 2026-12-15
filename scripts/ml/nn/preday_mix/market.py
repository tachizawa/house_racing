"""前日23:59までの単勝・複勝・馬連の支持率と学習年の払戻。"""

import datetime as dt
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from ..preday_value.data import P, read
from .runtime import D, check, msg


def records(path, second):
    w, o = (2046, 4) if second else (962, 0)
    with gzip.open(path, "rb") as source:
        buf = source.read()
    assert len(buf) % w == 0
    groups = {}
    for j in range(o, len(buf), w):
        if buf[j + 2] != 49 or buf[j + 27 : j + 31] == buf[j + 15 : j + 19]:
            continue
        row = buf[j : j + w - o]
        rid = row[11:27]
        if rid not in groups:
            yesterday = (
                (
                    dt.datetime.strptime(rid[:8].decode(), "%Y%m%d")
                    - dt.timedelta(days=1)
                )
                .strftime("%Y%m%d")
                .encode()
            )
            groups[rid] = (yesterday, {})
        prev, g = groups[rid]
        if (
            row[27:31] == prev[4:]
            and b"0000" <= row[31:35] <= b"2359"
            and row[3:11] <= prev
        ):
            g[row[31:35]] = row
    return {int(rid): [v[k] for k in sorted(v)] for rid, (_, v) in groups.items() if v}


def frac(x):
    return x / np.maximum(x.sum(-1, keepdims=True), 1e-10)


def fetch(a, n, s, width, size):
    b = np.ndarray(
        (len(a), n),
        dtype="S" + str(size),
        offset=s,
        buffer=a,
        strides=(a.itemsize, width),
    )
    return np.where((b >= b"0") & (b < b":"), b, b"0").astype(float)


def market(o1, o2, n):
    ar = np.array(o1, dtype="S962")
    w = fetch(ar, n, 45, 8, 4) / 10
    f = fetch(ar, n, 269, 12, 4) / 10
    f2 = fetch(ar, n, 273, 12, 4) / 10
    out = {}

    def add(k, v):
        out[k] = np.broadcast_to(v, (n,))

    add("cnt", len(ar))
    add("avail", w[-1] > 0)
    add("wide", (f2[-1] + 0.05) / (f[-1] + 0.05))
    for k, o, offset in [("w", w, 927), ("f", 0.5 * (f + f2), 938)]:
        volume = fetch(ar, 1, offset, 11, 11)
        q = frac((o > 0) / (o + 0.049))
        delta = np.diff(q * volume, axis=0, prepend=0).clip(min=0)
        v = np.diff(volume, axis=0, prepend=0).clip(min=0)
        cap = np.minimum(delta, 2 + v * np.maximum(0.065, q[-1] * 1.4))
        mass = frac(delta.T)
        add(k + "volume", np.log1p(volume[-1, 0]))
        add(k + "share", q[-1])
        add(k + "large", mass.max(1))
        add(k + "conc", (mass**2).sum(1))
        add(k + "cap", frac(cap.sum(0)))
        add(k + "root", frac(np.sqrt(delta).sum(0) ** 2))
        add(k + "small", frac(np.minimum(delta, 6).sum(0)))
        add(k + "breadth", frac((delta > 0.8).sum(0)))
        add(k + "multi", frac((delta > 4.8).sum(0)))
        add(k + "smooth", frac(np.median(q[len(q) // 3 :], 0)))
        for cut in [0.15, 0.55, 0.8]:
            ix = int(np.argmax(volume >= cut * volume[-1, 0]))
            add(k + "early" + str(cut), q[ix])
            add(k + "late" + str(cut), frac(cap[ix + 1 :].sum(0)))
        add(k + "diff", np.log((out[k + "share"] + 0.002) / (out[k + "cap"] + 0.002)))
    a = np.array(o2, dtype="S2042")
    ij = fetch(a, 153, 40, 13, 4).astype(int)
    t = fetch(a, 153, 44, 13, 6) / 10
    for j, prefix in [(-1, "q"), (0, "open")]:
        i, l = divmod(ij[j], 100)
        ok = (i > 0) & (i < l) & (l <= n)
        assert ok.sum() == n * (n - 1) // 2
        p = np.zeros((n, n))
        p[i[ok] - 1, l[ok] - 1] = (t[j, ok] > 0) / (t[j, ok] + 0.049)
        p = (p + p.T) / max(1e-10, p.sum())
        add(prefix + "vol", np.log1p(int(o2[j][2029:2040])))
        add(prefix + "share", frac(p.sum(1)))
        add(prefix + "root", frac(np.sqrt(p).sum(1) ** 2))
        add(prefix + "cover", frac((p > 0).sum(1)))
        add(prefix + "max", p.max(1) / (p.sum(1) + 0.0001))
        if j == -1:
            for pow in (0.25, 0.5, 1.0):
                s = frac(p.sum(1))
                for _ in range(4):
                    fitted = (
                        s[:, None]
                        * s[None, :]
                        * (1 / (1.001 - s[:, None]) + 1 / (1.001 - s[None, :]))
                    )
                    np.fill_diagonal(fitted, 0)
                    s = frac(
                        s
                        * ((p + 0.00001) ** pow).sum(1) ** (1 / pow)
                        / (((fitted + 0.00001) ** pow).sum(1) ** (1 / pow) + 1.0e-6)
                    )
                add("qfit" + str(pow), s)
            order = (-s).argsort().argsort()
            for r in [1, 3, 6]:
                for direction, mask in [("fav", order < r), ("tail", order >= r)]:
                    add(direction + str(r), frac(p[:, mask].sum(1)))
            for k in ["w", "f"]:
                add("q" + k, np.log((s + 0.001) / (out[k + "share"] + 0.001)))
    add("wf", out["qf"] - out["qw"])
    return np.column_stack(list(out.values())), list(out)


def extract(year):
    data = []
    for path in sorted(Path("data/odds_ts/raw").glob(str(year) + "*.bin.gz")):
        q = records(Path("data/odds_ts42/raw") / path.name, True)
        for rid, g in records(path, False).items():
            n = int(g[-1][35:37])
            if rid not in q or n < 5 or n > 18:
                continue
            assert int(q[rid][-1][35:37]) == n
            assert all(int(g[-1][43 + i * 8 : 45 + i * 8]) == i + 1 for i in range(n))
            m, cols = market(g, q[rid], n)
            data.append((rid, m))
    df = pd.DataFrame(
        np.concatenate([m for rid, m in data]).astype("float32"),
        columns=["o_" + c for c in cols],
    )
    df["rid"] = np.concatenate([np.full(len(m), rid, dtype="int64") for rid, m in data])
    df["u"] = df.groupby("rid").cumcount() + 1
    msg(year, df.shape, len(data), df.o_avail.mean())
    df.to_parquet(D / f"o{year}.pq", index=False)


def payments():
    pay = pd.concat(
        read(P, "payouts", "bet_type combination payout_yen", {"combination": str})
    )
    pay = pay[(pay.rid >= 2012 * 10**12) & (pay.rid < 2026 * 10**12)]
    pay.to_parquet(D / "pay.pq", index=False)
    v = pay[pay.bet_type.isin(["tansyo", "fukusyo"])].copy()
    v["u"] = v.combination.astype(int)
    v = v.pivot(
        index=["rid", "u"], columns="bet_type", values="payout_yen"
    ).reset_index()
    race = pd.concat(
        read(
            P,
            "payout_races",
            "henkan_umaban fuseiritu tokubarai",
            {"henkan_umaban": str},
        )
    )
    race = race[(race.rid >= 2012 * 10**12) & (race.rid < 2026 * 10**12)]
    assert (
        race.rid.is_unique and not race[["fuseiritu", "tokubarai"]].notna().any().any()
    )
    void = race[["rid", "henkan_umaban"]].dropna().copy()
    void["u"] = void.henkan_umaban.str.split(";")
    void = void.explode("u").astype({"u": "int64"})
    h = pd.read_parquet(
        D / "all.pq",
        columns=["rid", "u", "pos", "odds", "active"],
        filters=[("yr", ">=", 2012), ("yr", "<", 2026)],
    )
    assert set(h.rid) == set(race.rid)
    h = h.merge(void, how="left", validate="1:1").merge(v, how="left", validate="1:1")
    mismatch = h.pos.eq(1) != h.tansyo.notna()
    print(h[mismatch].head(15).to_string(), mismatch.sum())
    h["cost"] = h.active & h.henkan_umaban.isna()
    assert not (h.tansyo.notna() & ~h.cost).any()
    h.to_parquet(D / "labels.pq", index=False)
    msg(h.shape, h.cost.sum(), pay.bet_type.value_counts())


def main(*args):
    if not (D / "labels.pq").exists():
        payments()
    for y in range(2012, 2027):
        check()
        if not (D / f"o{y}.pq").exists():
            extract(y)
