"""3連複・3連単の確定支持率。予測時には過去走に限り使う。"""

import numpy as np
import pandas as pd

from ..preday_value.data import P
from .runtime import D, check, msg


def table(k):
    v = np.arange(18)
    if k in ["umatan", "umaren", "wide"]:
        a, b = np.meshgrid(v, v, indexing="ij")
        g = a != b if k == "umatan" else a < b
        return np.stack([a[g], b[g]], 1)
    a, b, c = np.meshgrid(v, v, v, indexing="ij")
    g = (a != b) & (a != c) & (b != c) if k == "sanrentan" else (a < b) & (b < c)
    return np.stack([a[g], b[g], c[g]], 1)


def code(cols):
    if len(cols) == 2:
        return cols[0] * 100 + cols[1]
    return cols[0] * 10000 + cols[1] * 100 + cols[2]


def main(*args):
    lab = pd.read_parquet(D / "all.pq", columns=["rid"], filters=[("yr", ">=", 2012)])
    r = np.unique(lab.rid.to_numpy())
    for k in list(args) or ["sanrenpuku", "sanrentan"]:
        check(4.5)
        path = D / f"mass_{k}.npy"
        lookup = table(k)
        if path.exists():
            continue
        msg(k, lookup.shape)
        ind = np.full(181819, -1, dtype=np.int32)
        ind[code((lookup + 1).T)] = np.arange(len(lookup))
        x = np.zeros((len(r), len(lookup)), np.float32)
        for i, p in enumerate(P):
            cols = ["race_id", "combination", "odds"] + (
                ["odds_high"] if k == "wide" else []
            )
            ds = p / ("odds_" + k + ".csv.gz")
            chunks = pd.read_csv(
                ds,
                usecols=cols,
                chunksize=400000,
                dtype={
                    "race_id": str,
                    "combination": str,
                    "odds": "float32",
                    "odds_high": "float32",
                },
            )
            for it, d in enumerate(chunks):
                keep = (d.race_id >= "2012") & ((d.race_id >= "20261017") == bool(i))
                if not keep.any():
                    continue
                d = d.loc[keep]
                a = d.race_id.to_numpy("int64")
                b = np.searchsorted(r, a)
                assert (r[b] == a).all()
                t = d.combination.str.replace("-", "", regex=False).to_numpy("int32")
                pos = ind[t]
                assert pos.min() >= 0
                price = d.odds if k != "wide" else (d.odds + d.odds_high) * 0.5
                price = price.to_numpy()
                assert not x[b, pos].any()
                x[b, pos] = np.where(price > 0, 1 / (price + 0.049), 0)
                if it % 60 == 0:
                    msg(k, it, int(a.max()), np.count_nonzero(x[:, 0]))
        s = x.sum(1, keepdims=True)
        msg(k, len(r), np.percentile(s, [0, 1, 50, 99, 100]), np.count_nonzero(s))
        assert s.min() > 0
        x /= s
        np.save(D / "tote_rid.npy", r)
        np.save(path, x.astype("float16"))
        del x
