"""当日オッズの変化は、過去走に限り参照する。"""

import gc
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from .market import fetch, frac
from .runtime import D, check, msg


def closing(ar, n):
    a = np.array(ar, dtype="S962")
    out = {}
    odds = fetch(a, n, 45, 8, 4) / 10
    low = fetch(a, n, 269, 12, 4) / 10
    upper = fetch(a, n, 273, 12, 4) / 10
    for k, o, t in [("w", odds, 927), ("p", (low + upper) * 0.5, 938)]:
        pool = fetch(a, 1, t, 11, 11)[:, 0]
        market = frac((o > 0) / (o + 0.05))
        vol = market * pool[:, None]
        w = np.maximum(0, np.diff(vol, axis=0))
        share = market[-1]

        def change(v, share=share):
            return np.log((v + 0.0002) / (share + 0.0002)).clip(-3, 3)

        out[k + "Price"] = np.log(share + 0.0002)
        out[k + "last"] = change(market[-2])
        out[k + "last3"] = change(market[-4])
        out[k + "last6"] = change(market[-7])
        out[k + "last15"] = change(market[-16])
        out[k + "last30"] = change(market[-31])
        out[k + "first"] = change(market[0])
        out[k + "terminal"] = change(frac(w[-1]))
        out[k + "tail"] = change(frac(w[-4:].sum(0)))
        out[k + "rise"] = change(frac(np.sqrt(w).sum(0) ** 2))
        out[k + "peak"] = w.max(0) / (vol[-1] + 1)
        out[k + "freq"] = frac((w > 1).sum(0))
        out[k + "lastDiff"] = change(frac(w[-3:-1].sum(0)))
        for pct in [0.01, 0.1, 0.25, 0.5, 0.7]:
            idx = int(np.argmax(pool >= pool[-1] * pct))
            out[k + str(pct)] = change(market[idx])
            out[k + "flow" + str(pct)] = change(frac(np.maximum(0, vol[-1] - vol[idx])))
        out[k + "flat"] = np.std(np.log(market[-12:] + 0.001), axis=0)
        out[k + "share"] = share
        out[k + "pool"] = np.full(n, np.log1p(pool[-1]))
        out[k + "ratio"] = np.full(n, pool[-2] / max(1, pool[-1]))
    for a in [
        "last",
        "last3",
        "last6",
        "last15",
        "first",
        "terminal",
        "tail",
        "flat",
        "Price",
        "rise",
        "peak",
        "0.1",
    ]:
        out["b" + a] = out["w" + a] - out["p" + a]
    return np.column_stack(list(out.values())), list(out)


def year(y):
    rec = []
    for f in sorted(Path("data/odds_ts/raw").glob(f"{y}*.bin.gz")):
        with gzip.open(f, "rb") as source:
            b = source.read()
        groups = {}
        assert len(b) % 962 == 0
        for i in range(0, len(b), 962):
            if b[i + 15 : i + 19] != b[i + 27 : i + 31] or b[i + 2] != 49:
                continue
            row = b[i : i + 962]
            if row[3:11] > row[11:19] or row[31:35] > b"2359":
                continue
            groups.setdefault(int(row[11:27]), {})[row[31:35]] = row
        for rid, r in groups.items():
            ar = [r[t] for t in sorted(r)]
            n = int(ar[-1][35:37])
            if n < 5 or n > 18 or len(ar) < 31:
                continue
            assert all(int(ar[-1][43 + 8 * j : 45 + 8 * j]) == j + 1 for j in range(n))
            m, cols = closing(ar, n)
            rec.append((rid, m))
    msg(y, len(rec))
    df = pd.DataFrame(np.concatenate([a for _, a in rec]), columns=cols).astype(
        "float32"
    )
    df["rid"] = np.concatenate([np.full(len(a), r, dtype="int64") for r, a in rec])
    df["u"] = df.groupby("rid").cumcount() + 1
    df.to_parquet(D / f"l{y}.pq", index=False)


def form(lo, hi):
    df = pd.concat(
        [pd.read_parquet(D / f"l{y}.pq") for y in range(max(2012, lo - 4), hi + 1)]
    )
    x = pd.read_parquet(
        D / "all.pq",
        columns=["rid", "u", "active", "id", "day", "yr", "odds", "pos"],
        filters=[("yr", ">=", lo - 4), ("yr", "<=", hi)],
    )
    x = x.merge(df, on=["rid", "u"], how="left", validate="1:1")
    assert x.rid.is_monotonic_increasing
    p = 1.0 / (x.odds + 0.045)
    q = p / p.groupby(x.rid).transform("sum")
    x["terminalGap"] = np.log((x.wshare + 0.0001) / (q + 0.0001)).clip(-3, 3)
    prev = (
        pd.Series(np.arange(len(x)) + 1)
        .where(x.active)
        .groupby(x.id, sort=False)
        .ffill()
        .groupby(x.id, sort=False)
        .shift()
        .fillna(0)
        .to_numpy(int)
    )
    assert (np.r_[0, x.day][prev] < x.day).all()
    ix = [prev]
    for j in range(3):
        ix.append(np.r_[0, prev][ix[-1]])
    out = {}
    for c in [*df.columns, "terminalGap"]:
        if c in ["rid", "u"]:
            continue
        z = np.r_[np.float32(np.nan), x[c].to_numpy("float32")]
        out["late_" + c] = z[ix[0]]
        out["late_avg" + c] = pd.DataFrame({j: z[k] for j, k in enumerate(ix)}).mean(1)
    h = pd.concat([x[["rid", "u", "yr"]], pd.DataFrame(out)], axis=1)
    msg(lo, h.shape, x.wshare.notna().mean())
    return h[h.yr >= lo].reset_index(drop=True)


def main():
    for y in range(2012, 2027):
        check()
        if not (D / f"l{y}.pq").exists():
            year(y)
    frames = []
    for lo in range(2012, 2027, 3):
        check(4.5)
        frames.append(form(lo, lo + 2))
        gc.collect()
    pd.concat(frames, ignore_index=True).to_parquet(D / "flow.pq", index=False)
