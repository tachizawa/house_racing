"""出走馬の表現を枠ごとに集計し、枠連の支持率と的中のずれを学習。"""

import gc

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..preday_value.network import SetNet
from . import frames as waku
from .runtime import D, check, msg, save
from .train import arrays, assemble, dev, loss


class Net(nn.Module):
    def __init__(self, m, seed):
        super().__init__()
        self.base = SetNet(m, 96, 0.35, seed % 2)
        self.base.out = nn.Linear(48, 25)
        self.head = nn.Sequential(
            nn.Linear(16 * 2 + 8, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )
        self.idx = torch.tensor(np.stack([waku.A, waku.B]), device=dev)

    def forward(self, x, m, w, pre):
        h = self.base(x.float(), m)
        z = F.softplus(h[:, :, 9:])  # sum individual horse strength
        pooled = (w @ z).clamp(min=0.001).log()
        a, b = pooled[:, self.idx[0]], pooled[:, self.idx[1]]
        t = torch.cat([a + b, (a - b).abs(), pre], 2)
        return self.head(t), h[:, :, :9]


def packet(lo, span):
    start = lo - span
    df = assemble(start, lo, lo + int(lo < 2026), "oatfl")
    df = df[df.n >= 9].reset_index(drop=True)
    x, m, y, _b = arrays(df, lo, start)
    r = df.rid.unique()
    lab = np.load(D / "waku_labels.npz")
    row = np.searchsorted(lab["rid"], r)
    assert (r == lab["rid"][row]).all()
    w = lab["frame"][row]
    assert np.array_equal(w > 0, m.cpu().numpy())
    fw = np.eye(9, dtype=np.float32)[w][:, :, 1:].transpose(0, 2, 1)
    z = np.load(D / "waku_pre.npy")[row]
    assert (z[:, :, 0].sum(1) > 0.9).mean() > 0.8
    z[:, :, :4] = np.log(0.0008 + z[:, :, :4]) + 4
    z[:, :, 4] = z[:, :, 4] / 5 - 1
    reps = fw.sum(2)
    aux = np.stack(
        [
            reps[:, waku.A] + reps[:, waku.B] - 3,
            np.abs(reps[:, waku.A] - reps[:, waku.B]),
            np.broadcast_to(waku.A == waku.B, z.shape[:2]),
        ],
        2,
    )
    pre = np.concatenate([z, aux], 2)
    p = torch.tensor(pre, dtype=torch.float32, device=dev)
    mask = torch.tensor(lab["valid"][row], device=dev)
    t = row[: len(y)]
    valid = torch.tensor((lab["share"][t] > 0), device=dev)
    q = torch.tensor(lab["share"][t], dtype=torch.float32, device=dev)
    wins = torch.tensor(
        waku.frac((lab["payout"][t] > 0).astype(np.float32)), device=dev
    )
    return x, m, y, torch.tensor(fw, device=dev), p, mask, valid, q, wins, r[len(y) :]


def fit(pack, seed, task):
    torch.manual_seed(433 + seed)
    x, m, y, w, pre, _mask, v, q, wins, _r = pack
    net = Net(x.shape[-1], seed).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.05, fused=True)
    n = len(y)
    res = []
    for ep in range(1, 9):
        net.train()
        for j in torch.randperm(n, device=dev).split(256):
            opt.zero_grad(set_to_none=True)
            h, hx = net(x[j], m[j], w[j], pre[j])
            h0, h1, h2 = h.unbind(-1)

            def cls(s, t, j=j):
                return (
                    -(F.log_softmax(s.masked_fill(~v[j], -1.0e4), 1) * t).sum(1).mean()
                )

            error = (
                0.8 * cls(h0, q[j])
                + cls(h1 + q[j].clamp(min=1e-5).log(), wins[j])
                + 0.5 * cls(h2, wins[j])
            )
            error += loss(hx, y[j], task) * 0.75
            error.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        if ep in [3, 5, 8]:
            net.eval()
            with torch.no_grad():
                pred = torch.cat(
                    [
                        net(
                            x[j : j + 512],
                            m[j : j + 512],
                            w[j : j + 512],
                            pre[j : j + 512],
                        )[0]
                        for j in range(n, len(x), 512)
                    ]
                )
                res.append(pred.cpu().numpy())
    return np.stack(res)


def main(years="2024,2022", spans="6,10", n="4"):
    for lo in map(int, years.split(",")):
        for span in map(int, spans.split(",")):
            check(6)
            pack = None
            for seed in range(int(n)):
                for j in range(3):
                    name = "frame"
                    path = D / f"{name}{span}_{lo}_{seed}_{j}.npy"
                    if path.exists():
                        continue
                    check()
                    if pack is None:
                        pack = packet(lo, span)
                        np.save(D / f"frame_{lo}_r.npy", pack[-1])
                        gc.collect()
                    a = fit(pack, seed, j)
                    save(path, a)
                    msg(lo, span, seed, j, np.std(a[-1], axis=(0, 1)).round(3))
            del pack
            gc.collect()
            torch.cuda.empty_cache()
