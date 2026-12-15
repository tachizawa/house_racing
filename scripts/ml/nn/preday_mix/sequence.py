"""過去6走の情報と今回の出走条件を使う着順・支持率モデル。"""

import gc

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..preday_value.network import SetNet
from .runtime import D, check, msg, save
from .train import arrays, assemble, dev, loss


def history(df, lo, hi):
    h = pd.read_parquet(D / "history.pq", filters=[("yr", "<=", hi)])
    col = [
        c
        for c in h
        if c not in ["rid", "yr", "day", "date", "J", "K", "tr", "j", "kg0"]
        and not c.startswith("prev")
    ]
    nt = int((h.yr < lo).sum())
    raw = np.empty((len(h) + 1, len(col)), dtype=np.float32)
    raw[0] = 0
    for j, c in enumerate(col):
        a = h[c].to_numpy(dtype=np.float32)
        mu, sd = np.nanmean(a[:nt]), np.nanstd(a[:nt])
        raw[1:, j] = np.nan_to_num((a - mu) / max(sd, 1e-5)).clip(-4, 4)
    assert np.isfinite(raw).all()
    prev = h[["prev"] + ["prev" + str(i) for i in range(1, 6)]].to_numpy("int32")
    ix = h.set_index(["rid", "u"]).index.get_indexer(
        pd.MultiIndex.from_frame(df[["rid", "u"]])
    )
    assert (ix >= 0).all()
    indices = prev[ix]
    assert np.all(np.r_[0, h.day][indices] < h.day.to_numpy()[ix, None])
    r, iv = np.unique(df.rid, return_inverse=True)
    u = df.u.to_numpy("int64") - 1
    size = (len(r), 18, 6)
    arg = torch.zeros(size, dtype=torch.int32, device=dev)
    arg[iv, u] = torch.tensor(indices, device=dev)
    same = []
    for a, b, scale in [
        ("date", "date", 90),
        ("dist", "dist", 400),
        ("venue", "venue", 0),
        ("track", "track", 0),
        ("surf", "surf", 0),
        ("u", "u", 8),
        ("cl", "cl", 1),
        ("J", "j", 0),
        ("tr", "tr", 0),
        ("K", "kg", 3),
        ("gate", "gate", 0.5),
    ]:
        v = h[a].to_numpy(dtype=float)[ix, None]
        w = np.r_[0.0, h[b].to_numpy(dtype=float)][indices]
        z = (v - w) / scale if scale else (v == w).astype(float)
        if a == "date":
            z = np.log1p(z)
        same.append(np.nan_to_num(z.clip(-4, 4)).astype("float32"))
    rel = torch.zeros((*size, len(same)), dtype=torch.float16, device=dev)
    for i, col in enumerate(same):
        rel[iv, u, :, i] = torch.tensor(col, dtype=torch.float16, device=dev)
    return torch.tensor(raw, dtype=torch.float16, device=dev), arg, rel


class Seq(nn.Module):
    def __init__(self, dim, extra, seed):
        super().__init__()
        self.past = nn.Sequential(
            nn.Linear(extra, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(48, 32),
            nn.SiLU(),
        )
        self.weight = nn.Linear(32, 4)
        self.linear = nn.Linear(dim, 32)
        self.head = SetNet(dim + 64, 128, 0.35, seed % 2 == 1)

    def forward(self, x, mask, h, ix, rel):
        ok = ix > 0
        z = self.past(torch.cat([h[ix], rel], dim=-1).float())
        context = self.linear(x).unsqueeze(2)
        weights = (
            self.weight(z + context).masked_fill(~ok[:, :, :, None], -1e4).softmax(2)
        )
        z = z * ok[:, :, :, None]
        avg = (weights.unsqueeze(4) * z.unflatten(3, (4, 8))).sum(2).flatten(2)
        return self.head(torch.cat([x, z[:, :, 0], avg], dim=-1), mask)


def fit(pack, seq, task, seed):
    torch.manual_seed(407 + seed)
    x, m, y, base = pack
    n = len(y)
    h, ix, rel = seq
    net = Seq(x.shape[-1], h.shape[-1] + rel.shape[-1], seed).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.06, fused=True)
    est = []

    def forward(j):
        return net(x[j].float(), m[j], h, ix[j], rel[j])

    for ep in range(1, 11):
        net.train()
        if ep == 7:
            opt.param_groups[0]["lr"] = 0.00065
        for j in torch.randperm(n, device=dev).split(256):
            opt.zero_grad(set_to_none=True)
            error = loss(forward(j), y[j], task)
            error.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        if ep in [2, 4, 6, 10]:
            net.eval()
            with torch.no_grad():
                v = torch.cat(
                    [forward(slice(j, j + 256)) for j in range(n, len(m), 256)]
                )
                avg = (v * m[n:, :, None]).sum(1, keepdim=True) / m[n:].sum(1)[
                    :, None, None
                ]
                a = (v - avg)[m[n:]].cpu().numpy()
                assert len(a) == len(base) and np.isfinite(a).all()
                est.append(a)
    return np.stack(est)


def main(inputs, folds, span, seeds=4, tasks="012"):
    for lo in map(int, folds.split(",")):
        hi = {2022: 2023, 2024: 2025}.get(lo, lo)
        start = max(2012, lo - int(span))
        key = f"s{inputs}{span}_{lo}"
        pack = None
        for i in range(int(seeds)):
            for task in map(int, tasks):
                path = D / f"{key}_{task}_{i}.npy"
                if path.exists():
                    continue
                check(4 if pack else 5.5)
                if pack is None:
                    df = assemble(start, lo, hi, inputs)
                    pack = arrays(df, lo, start)
                    ref = df[["rid", "u"]]
                    del df
                    gc.collect()
                    seq = history(ref, lo, hi)
                    pack[-1].to_parquet(D / f"{key}.pq", index=False)
                    msg("allocated", torch.cuda.memory_allocated() / 2**30)
                a = fit(pack, seq, task, i)
                save(path, a)
                msg(key, task, i, np.std(a[-1], 0).round(2))
        if pack is not None:
            del pack, seq
        gc.collect()
        torch.cuda.empty_cache()
