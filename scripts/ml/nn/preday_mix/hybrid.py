"""過去6走・前日の売れ方・着順別の3連単支持率を使うモデル。"""

import gc

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from ..preday_value.network import SetNet
from .runtime import D, check, msg, save
from .sequence import history
from .tote import code, table
from .train import arrays, assemble, dev


def outcomes(r, k):
    raw = pd.read_parquet(
        D / "pay.pq",
        filters=[
            ("bet_type", "==", k),
            ("rid", ">=", int(r.min())),
            ("rid", "<=", int(r.max())),
        ],
    )
    raw = raw[raw.rid.isin(r)]
    grid = table(k)
    lookup = np.full(181819, -1, dtype=int)
    lookup[code((grid + 1).T)] = np.arange(len(grid))
    tick = lookup[
        raw.combination.str.replace("-", "", regex=False).astype(int).to_numpy()
    ]
    assert tick.min() >= 0 and raw.rid.nunique() == len(r)
    a = np.searchsorted(r, raw.rid)
    return a, tick, raw.payout_yen.to_numpy()


def labels(r, k):
    a, ix, _pay = outcomes(r, k)
    ans = np.full((len(r), np.bincount(a).max()), -1, dtype=np.int64)
    j = np.argsort(a, kind="stable")
    pos = np.arange(len(j)) - np.repeat(
        np.cumsum(np.bincount(a)) - np.bincount(a), np.bincount(a)
    )
    ans[a[j], pos] = ix[j]
    return ans


def scores(h, idx, mode):
    # three ordered market factors, three displacements and multi-task auxiliaries
    u, v, w = idx
    a, b, c, d, e, f, g, i, j, *_ = h.unbind(2)
    if mode == 0:
        x, y, t = d, e, f
    elif mode == 1:
        x, y, t = d + 0.6 * e, d + 0.5 * f, 0.75 * d
    else:
        x, y, t = (d + g) * 0.5, (e + i) * 0.5, (f + j) * 0.5
    base = a[:, u] + b[:, v] + c[:, w]
    dif = x[:, u] + y[:, v] + t[:, w]
    return base, dif, torch.stack([a, b, c, x, y, t], dim=-1)


def objective(netout, y, ids, q, ix, mode):
    p, pos, rw, rf, qn, _e1, _e2, tr, _wd = y.unbind(-1)
    valid = p > 0
    b, d, raw = scores(netout, ids, mode)
    m = q > 0
    lp = q.clamp_min(1e-9).log()

    def nll(v):
        logprob = F.log_softmax(v.masked_fill(~m, -1.0e4), dim=1)
        return -(logprob.gather(1, ix.clamp_min(0)) * (ix >= 0)).sum(1) / (ix >= 0).sum(
            1
        )

    def ce(v, t):
        return F.cross_entropy(v.masked_fill(~valid, -1.0e4), t)

    def norm(t):
        return t / t.sum(1, keepdim=True).clamp_min(1)

    value = F.cross_entropy(b.masked_fill(~m, -1.0e4), q)
    edge = nll(lp + d).mean()
    a, g, i, j, k, l, o, r, s = netout[:, :, 6:].unbind(2)
    aux = ce(a, p) + ce(g, qn) + ce(i, tr)
    for h, t in zip((j, k, l), [norm((pos == i).float()) for i in (1, 2, 3)]):
        aux = aux + ce(h, t)
    shrink = (raw[:, :, 3:].square() * valid[:, :, None]).sum() / (valid.sum() * 3)
    wins = norm((rw > 0).float())
    top = norm((rf > 0).float())
    aux2 = ce(o + p.clamp_min(1.0e-7).log(), wins) + ce(
        r + tr.clamp_min(1.0e-7).log(), top
    )
    aux2 += ce(s + qn.clamp_min(1.0e-7).log(), norm(((pos <= 2) & (pos > 0)).float()))
    if mode == 0:
        return edge + 0.5 * value + 0.18 * aux + 0.25 * aux2 + 0.045 * shrink
    if mode == 1:
        pred = b.detach() + d
        return (
            0.8 * edge
            + 0.2 * nll(pred).mean()
            + 0.6 * value
            + 0.13 * aux
            + 0.24 * aux2
            + 0.06 * shrink
        )
    # off-policy monetary loss: compare observed winning tickets with the predicted mass.
    est = F.log_softmax(b.detach().masked_fill(~m, -1.0e4), dim=1)
    weight = (est - lp).gather(1, ix.clamp_min(0)).clamp(-1.8, 1.8).exp()
    rwd = (weight * (ix >= 0)).sum(1) / (ix >= 0).sum(1)
    return (
        0.60 * edge
        + 0.4 * (rwd * nll(est + d)).mean()
        + 0.8 * value
        + 0.18 * aux
        + 0.20 * aux2
        + 0.06 * shrink
    )


class Hybrid(nn.Module):
    def __init__(self, m, a, seed):
        super().__init__()
        self.memory = nn.Sequential(
            nn.Linear(a, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 48),
            nn.SiLU(),
        )
        self.key = nn.Linear(48, 16)
        self.query = nn.Linear(m, 16)
        self.offset = nn.Parameter(
            torch.tensor(
                [[0.0, -0.4, -0.8, -1.2, -1.6, -2.0], [0.0] * 6, [0.0] * 6, [0.0] * 6]
            )
        )
        self.market = nn.Sequential(
            nn.Linear(24, 32), nn.SiLU(), nn.Dropout(0.12), nn.Linear(32, 24), nn.SiLU()
        )
        self.purse = nn.Sequential(
            nn.Linear(192, 48), nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, 32)
        )
        size = m + 96 + 32
        self.body = SetNet(size, 128, 0.36, seed % 2)
        self.body.out = nn.Linear(64, 15)

    def forward(self, x, m, raw, ix, rel, f):
        z = self.memory(torch.cat([raw[ix], rel], 3).float())
        key = self.key(z).unflatten(-1, (4, 4))
        q = self.query(x).unflatten(-1, (4, 4))
        attend = (key * q.unsqueeze(2)).sum(-1) / 2 + self.offset.T
        attend = attend.masked_fill(ix.unsqueeze(-1) == 0, -1.0e4).softmax(2)
        z = z * (ix > 0).unsqueeze(-1)
        h = (attend.unsqueeze(-1) * z.unflatten(-1, (4, 12))).sum(2).flatten(-2)
        burst = self.purse(self.market(f.float()).flatten(-2))
        x = torch.cat([x, burst], 2)
        return self.body(torch.cat([x, h, z[:, :, 0]], 2), m)


def flowmatrix(df, start, hi):
    ref = pd.MultiIndex.from_frame(df[["rid", "u"]])
    r, j = np.unique(df.rid, return_inverse=True)
    u = df.u.to_numpy(int) - 1
    x = torch.zeros((len(r), 18, 8, 24), device=dev, dtype=torch.float16)
    for y in range(start, hi + 1):
        z = np.load(D / f"burst_{y}.npz")
        i = ref.get_indexer(pd.MultiIndex.from_arrays([z["rid"], z["u"]]))
        sel = i >= 0
        a = i[sel]
        x[j[a], u[a]] = torch.tensor(z["mat"][sel], device=dev)
    return x


def train_one(pack, aux, mode, seed):
    torch.manual_seed(867 + seed)
    x, m, y, base = pack
    n = len(y)
    (h, ix, rel), f, ids, od, labels = aux
    net = Hybrid(x.shape[-1], h.shape[-1] + rel.shape[-1], seed).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00165, weight_decay=0.06, fused=True)

    def pred(j):
        return net(x[j].float(), m[j], h, ix[j], rel[j], f[j])

    est = []
    for ep in range(1, 13):
        net.train()
        if ep == 8:
            opt.param_groups[0]["lr"] = 0.00055
        for j in torch.randperm(n, device=dev).split(256):
            opt.zero_grad(set_to_none=True)
            cost = objective(pred(j), y[j], ids, od[j].float(), labels[j], mode)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        if ep in (3, 5, 8, 12):
            net.eval()
            with torch.no_grad():
                raw = torch.cat(
                    [pred(slice(j, j + 256)) for j in range(n, len(m), 256)]
                )
                a = raw[:, :, :6].clone()
                if mode == 1:
                    a[:, :, 3:] = torch.stack(
                        [
                            raw[:, :, 3] + raw[:, :, 4] * 0.6,
                            raw[:, :, 3] + raw[:, :, 5] * 0.5,
                            raw[:, :, 3] * 0.75,
                        ],
                        -1,
                    )
                if mode == 2:
                    a[:, :, 3:] = (raw[:, :, 3:6] + raw[:, :, 6:9]) * 0.5
                avg = (a * m[n:, :, None]).sum(1, keepdim=True) / m[n:].sum(1)[
                    :, None, None
                ]
                v = (a - avg)[m[n:]].cpu().numpy()
                assert len(v) == len(base) and np.isfinite(v).all()
                est.append(v)
    return np.stack(est)


def build(key, span, year):
    hi = year + int(year < 2026)
    start = year - span
    d = assemble(start, year, hi, key)
    r = d.rid.unique()
    r = r[r < year * 10**12]
    pack = arrays(d, year, start)
    ref = d[["rid", "u"]]
    del d
    gc.collect()
    seq = history(ref, year, hi)
    f = flowmatrix(ref, start, hi)
    k = "sanrentan"
    ind = np.searchsorted(np.load(D / "tote_rid.npy"), r)
    q = torch.tensor(np.load(D / f"mass_{k}.npy", mmap_mode="r")[ind], device=dev)
    aux = (
        seq,
        f,
        torch.tensor(table(k).T, device=dev),
        q,
        torch.tensor(labels(r, k), device=dev),
    )
    msg("allocated MB", torch.cuda.memory_allocated() // 2**20)
    return pack, aux


def one(year):
    key, span, kind, count = "oatfl", 10, "both", 4
    prefix = f"jr{kind}{key}{span}_{year}"
    pack = None
    for seed in range(count):
        for mode in range(3):
            name = D / f"{prefix}_{mode}_{seed}.npy"
            if name.exists():
                continue
            check(7 if pack is None else 4)
            if pack is None:
                pack, aux = build(key, span, year)
                pack[-1].to_parquet(D / f"{prefix}.pq", index=False)
            a = train_one(pack, aux, mode, seed)
            save(name, a)
            msg(prefix, seed, mode, a[-1].std(0).round(3))
