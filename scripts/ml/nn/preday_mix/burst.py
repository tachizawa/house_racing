"""前日の単勝・複勝の売上を各8区間に分けた時系列。"""

from pathlib import Path

import numpy as np

from .market import fetch, frac, records
from .runtime import D, check, msg


def extract(o, n):
    arr = np.array(o, dtype="S962")
    w = fetch(arr, n, 45, 8, 4) / 10
    pl = (fetch(arr, n, 269, 12, 4) + fetch(arr, n, 273, 12, 4)) / 20
    out = []
    hm = fetch(arr, 1, 31, 4, 4)
    for odds, off in [(w, 927), (pl, 938)]:
        t = fetch(arr, 1, off, 11, 11)
        p = frac((odds > 0) / (odds + 0.049))
        diff = np.diff(p * t, axis=0, prepend=0)
        q = diff.clip(min=0)
        v = np.diff(t, axis=0, prepend=0).clip(min=0)
        base = q.sum(0)
        c = np.maximum(0.025, p[-1])
        level = ((t - 0.5 * v) / max(1, t[-1, 0])).clip(0, 0.9999)
        u = np.eye(8)[(level * 8).astype(int).ravel()].T

        def by(z, u=u):
            return u @ z

        local = by(q)
        share = frac(local)
        changes = frac(p[-1][None, :] + 0.00001)
        surprise = np.clip((q - v * c) / np.sqrt(1 + v * c), -2, 10)
        highest = np.zeros((8, n))
        for i in range(8):
            if u[i].sum():
                highest[i] = surprise[u[i] > 0].max(0)

        def log(x):
            return np.log(x + 0.0005)

        delta = np.diff(hm // 100 * 60 + hm % 100, axis=0, prepend=0).clip(
            min=1, max=30
        )
        for z in [
            log(share) + 3.2,
            log(share) - log(changes),
            log(frac(by(np.sqrt(q)))) + 3,
            log(frac(by(np.minimum(3, q)))) + 3,
            log(frac(by(np.minimum(q, 1 + 2.5 * v * c)))) + 3,
            local / (0.5 + base) * 8 - 1,
            highest,
            np.sqrt(by(q > 0.7)),
            np.sqrt(by(q > 6)),
            np.sqrt(by(q > 30)),
            np.log1p(by(v)) - 6,
            np.log1p(by(delta)) - 3,
        ]:
            out.append(np.broadcast_to(z, (8, n)).T)
    return np.stack(out, axis=2).clip(-5, 6)


def main():
    for y in range(2012, 2027):
        path = D / f"burst_{y}.npz"
        if path.exists():
            continue
        check()
        chunks = []
        for f in sorted(Path("data/odds_ts/raw").glob(f"{y}*.bin.gz")):
            for rid, o in records(f, False).items():
                n = int(o[-1][35:37])
                if 5 <= n <= 18:
                    chunks.append((rid, extract(o, n)))
        rid = np.concatenate([np.full(len(v), r) for r, v in chunks])
        u = np.concatenate([np.arange(1, len(v) + 1) for r, v in chunks])
        mat = np.concatenate([v for _, v in chunks]).astype(np.float16)
        assert np.isfinite(mat).all()
        np.savez(path, rid=rid, u=u, mat=mat)
        msg(y, len(chunks), mat.shape)
