"""前日枠連の時系列、登録時の枠構成、過去年の教師。"""

from pathlib import Path

import numpy as np
import pandas as pd

from ..preday_value.data import P
from .market import fetch, frac, records
from .runtime import D, check, msg

A, B = np.triu_indices(8)
lookup = np.zeros((8, 8), int)
lookup[A, B] = lookup[B, A] = np.arange(36)


def features(y):
    r = []
    for f in sorted(Path("data/odds_ts/raw").glob(f"{y}*.bin.gz")):
        for rid, rows in records(f, False).items():
            if int(rows[-1][35:37]) < 9:
                continue
            ar = np.array(rows, dtype="S962")
            t = fetch(ar, 1, 949, 11, 11)
            if t[-1, 0] < 2:
                continue
            w = fetch(ar, 36, 605, 9, 5)
            u = fetch(ar, 36, 603, 9, 2).astype(int)
            p = np.zeros_like(w)
            i, j = divmod(u, 10)
            a, b = np.where((i > 0) & (j >= i) & (j <= 8) & (w > 0))
            p[a, lookup[i[a, b] - 1, j[a, b] - 1]] = 1 / (w[a, b] / 10 + 0.049)
            q = frac(p)
            v = np.maximum(0, np.diff(t * q, axis=0, prepend=0))
            early = q[np.argmax(t >= t[-1] * 0.35)]
            cap = frac(
                np.minimum(
                    v, 1 + np.maximum(0, np.diff(t, axis=0, prepend=0)) * 0.09
                ).sum(0)
            )
            root = frac(np.sqrt(v).sum(0) ** 2)
            r.append(
                (rid, np.log1p(t[-1, 0]), np.stack([q[-1], cap, root, early], axis=1))
            )
    msg(y, len(r))
    return r


def main():
    h = pd.read_parquet(
        D / "all.pq", columns=["rid", "u", "n", "frame"], filters=[("yr", ">=", 2012)]
    )
    h = h[h.n >= 9]
    rid = np.unique(h.rid.to_numpy())
    w = (
        h.pivot(index="rid", columns="u", values="frame")
        .reindex(index=rid, columns=np.arange(1, 19))
        .fillna(0)
        .to_numpy(int)
    )
    valid = np.eye(9)[w].sum(1)[:, 1:]
    possible = (valid[:, A] > 0) & (valid[:, B] > 0) & ((A != B) | (valid[:, A] > 1))
    # 登録時の枠順を使い、販売条件が変わる取消は精算時に処理する。
    train = rid < 2026 * 10**12
    prev = rid[train]
    pay = pd.read_parquet(D / "pay.pq", filters=[("bet_type", "==", "wakuren")])
    pay = pay[pay.rid.isin(prev)]
    payout = np.zeros((len(prev), 36), dtype="int32")
    i, j = pay.combination.str.split("-", expand=True).to_numpy(int).T - 1
    payout[np.searchsorted(prev, pay.rid), lookup[i, j]] = pay.payout_yen
    odds = np.zeros((len(prev), 36), np.float32)
    for ix, p in enumerate(P):
        for g in pd.read_csv(
            p / "odds_wakuren.csv",
            usecols=["race_id", "combination", "odds"],
            chunksize=250000,
            dtype={"race_id": str},
        ):
            g = g[
                g.race_id.str.fullmatch(r"[0-9]{16}")
                & (g.race_id >= "2012")
                & ((g.race_id >= "20261017") == bool(ix))
            ]
            if g.empty:
                continue
            g = g[g.race_id.astype("int64").isin(prev)]
            if g.empty:
                continue
            i, j = g.combination.str.split("-", expand=True).to_numpy(int).T - 1
            odds[np.searchsorted(prev, g.race_id.astype("int64")), lookup[i, j]] = (
                g.odds.fillna(0)
            )
    q = frac((odds > 0) / (odds + 0.045))
    np.savez(
        D / "waku_labels.npz", rid=rid, frame=w, valid=possible, payout=payout, share=q
    )
    pre = np.zeros((len(rid), 36, 5), np.float32)
    for y in range(2012, 2027):
        check()
        for k, vol, x in features(y):
            pos = np.searchsorted(rid, k)
            if pos >= len(rid) or rid[pos] != k:
                raise ValueError(k)
            pre[pos, :, :4] = x
            pre[pos, :, 4] = vol
    np.save(D / "waku_pre.npy", pre)
