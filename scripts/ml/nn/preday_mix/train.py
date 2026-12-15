"""年境界で学習と予測を分け、出走馬を18頭までの集合として扱う。"""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ..preday_value.data import data, soft
from ..preday_value.network import stdframe
from .runtime import D, check, msg

torch.set_float32_matmul_precision("high")
dev = "cuda"


def gpu():
    check(5)
    torch.cuda.set_per_process_memory_fraction(0.36)
    if torch.cuda.mem_get_info()[0] < 3.8 * 2**30:
        raise MemoryError("GPUメモリ不足。空き容量を確認して再実行してください")


def assemble(start, lo, hi, inputs):
    years = list(range(start, hi + 1))
    df = data(D, start, hi, years)
    df = df[df.n <= 18].reset_index(drop=True)
    if "o" in inputs:
        odd = pd.concat([pd.read_parquet(D / f"o{y}.pq") for y in years])
        assert odd.rid.isin(df.rid).all()
        for c in odd:
            if c.startswith("o_") and not any(
                s in c
                for s in [
                    "avail",
                    "cnt",
                    "vol",
                    "wide",
                    "diff",
                    "qw",
                    "qf",
                    "wf",
                    "max",
                    "conc",
                    "large",
                ]
            ):
                odd[c] = np.log(0.0005 + odd[c])
        df = df.merge(odd, on=["rid", "u"], how="left", validate="1:1")
        del odd
    if "l" in inputs:
        ext = pd.read_parquet(
            D / "flow.pq", filters=[("yr", ">=", start), ("yr", "<=", hi)]
        )
        df = df.merge(ext, on=["rid", "u", "yr"], how="left", validate="1:1")
    if "f" in inputs:
        ext = pd.read_parquet(
            D / "form.pq", filters=[("yr", ">=", start), ("yr", "<=", hi)]
        )
        df = df.merge(ext, on=["rid", "u", "yr"], how="left", validate="1:1")
    if "a" in inputs:
        ext = pd.read_parquet(
            D / "extra.pq", filters=[("yr", ">=", start), ("yr", "<=", hi)]
        )
        df = df.merge(ext, on=["rid", "u", "yr"], how="left", validate="1:1")
    if "t" in inputs:
        ext = pd.read_parquet(
            D / "work.pq", filters=[("yr", ">=", start), ("yr", "<=", hi)]
        )
        df = df.merge(ext, on=["rid", "u", "yr"], how="left", validate="1:1")
    assert df.rid.is_monotonic_increasing
    return df


def targets(d, lo, start):
    y = d.merge(
        pd.read_parquet(
            D / "labels.pq",
            filters=[("rid", ">=", start * 10**12), ("rid", "<", lo * 10**12)],
        ),
        how="left",
        validate="1:1",
    )
    for b in ["umaren", "umatan", "sanrenpuku", "wide"]:
        m = pd.read_parquet(
            D / (b + ".pq"),
            filters=[("rid", ">=", start * 10**12), ("rid", "<", lo * 10**12)],
        )
        y = y.merge(m, how="left", validate="1:1")
    assert not y.cost.isna().any()
    p = soft(-np.log(y.odds + 0.045), y.rid)
    return np.column_stack(
        [
            p,
            y.pos.fillna(0),
            y.tansyo.fillna(0) / 100,
            y.fukusyo.fillna(0) / 100,
            *[
                y[c].fillna(0)
                for c in ["umaren", "umatan0", "umatan1", "sanrenpuku", "wide"]
            ],
        ]
    )


def arrays(df, lo, start):
    cut = lo * 10**12
    nt = int((df.rid < cut).sum())
    base = (
        df.iloc[nt:][["rid", "yr", "u", "n", "cl", "track"]]
        .astype("int64")
        .copy()
        .reset_index(drop=True)
    )
    if "o_avail" in df:
        base["avail"] = df.o_avail.iloc[nt:].fillna(0).to_numpy()
    train = df.iloc[:nt][["rid", "u"]]
    r, iv = np.unique(df.rid.to_numpy(), return_inverse=True)
    m = (r < cut).sum()
    u = df.u.to_numpy().astype(int) - 1
    assert u.min() == 0 and u.max() <= 17 and m > 0 and m < len(r)
    y = targets(train, lo, start)
    t = np.zeros((m, 18, y.shape[1]), dtype=np.float32)
    t[iv[:nt], u[:nt]] = y
    assert np.allclose(t[:, :, 0].sum(1), 1, atol=0.001)
    mask = torch.zeros((len(r), 18), dtype=torch.bool, device=dev)
    mask[iv, u] = True
    x = stdframe(df, nt)
    a = torch.zeros((len(r), 18, x.shape[1]), dtype=torch.float16, device=dev)
    for j in range(0, len(x), 40000):
        sl = slice(j, j + 40000)
        a[iv[sl], u[sl]] = torch.tensor(x[sl], dtype=torch.float16, device=dev)
    msg(lo, a.shape, m)
    return a, mask, torch.tensor(t, device=dev), base


def loss(h, y, task):
    p, pos, rw, rf, q, ex1, ex2, tr, wd = y.unbind(-1)
    v = p > 0

    def cls(h, t, m=v):
        return -(F.log_softmax(h.masked_fill(~m, -1.0e4), dim=1) * t).sum(1).mean()

    def log(x):
        return x.clamp(min=1e-6).log()

    def norm(x):
        return x / x.sum(1, keepdim=True).clamp(min=1e-6)

    win = norm((rw > 0).float())
    two = norm(((pos > 0) & (pos <= 2)).float())
    three = norm(((pos > 0) & (pos <= 3)).float())
    place = norm((rf > 0).float())
    a, b, c, d, e, f, g, i, j = h.unbind(-1)
    res = 0.4 * cls(a, p) + 0.2 * cls(b, q) + 0.2 * cls(c, tr)
    if task == 0:
        res += (
            cls(d + log(p), win)
            + 0.8 * cls(e + log(q), two)
            + 0.8 * cls(f + log(tr), three)
        )
        res += 0.25 * cls(g, win) + 0.3 * cls(i, two) + 0.3 * cls(j, three)
    elif task == 1:
        res += (
            cls(d + log(ex1), win)
            + 0.7 * cls(e + log(ex2), norm((pos == 2).float()))
            + 0.8 * cls(f + log(wd), three)
        )
        for k, r, cap in [(g, rw, 80), (i, rf, 25)]:
            t = k.clamp(-4, 2)
            res += 0.45 * ((t.exp() - t * r.clip(max=cap)) * v).sum() / v.sum()
        res += 0.6 * cls(j + log(p) * 0.73, place)
    elif task == 2:
        for k in range(6):
            m = v & ((pos > k) | (pos == 0))
            truth = norm((pos == k + 1).float())
            res += cls(
                [d, e, f, g, i, j][k] + log(p) * [1, 0.8, 0.68, 0.6, 0.54, 0.48][k],
                truth,
                m,
            ) / (1 + 0.42 * k)
        res += 0.5 * cls(d + log(q), two) + 0.6 * cls(d + log(tr), three)
    return res
