"""着順・支持率・市場からのずれを同時に学習するレース単位のネットワーク。"""

import numpy as np
import gc
from .data import data, labels, soft
import torch
from torch import nn
from torch.nn import functional as F

device = "cuda"
torch.set_float32_matmul_precision("high")


class SetNet(nn.Module):
    def __init__(self, m, w, drop, attention):
        super().__init__()
        self.first = nn.Sequential(
            nn.Linear(m, w),
            nn.LayerNorm(w),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(w, w),
            nn.LayerNorm(w),
            nn.SiLU(),
        )
        self.cross = (
            nn.MultiheadAttention(w, 4, dropout=0.06, batch_first=True)
            if attention
            else None
        )
        self.comb = nn.Sequential(
            nn.Linear(w * 2, w),
            nn.LayerNorm(w),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(w, w // 2),
            nn.SiLU(),
        )
        self.out = nn.Linear(w // 2, 9)

    def forward(self, x, mask):
        z = self.first(x)
        if self.cross:
            ctx = self.cross(z, z, z, key_padding_mask=(~mask), need_weights=False)[0]
        else:
            ctx = (z * mask[:, :, None]).sum(1, keepdim=True) / mask.sum(1)[
                :, None, None
            ]
            ctx = ctx.expand_as(z)
        h = self.out(self.comb(torch.cat([z, ctx], dim=-1)))
        return h


def masked_loss(x, y, mask):
    return -(F.log_softmax(x.masked_fill(~mask, -1.0e4), dim=1) * y).sum(1).mean()


def loss_fn(h, y, kind):
    p = y[:, :, 0]
    pos = y[:, :, 1]
    valid = p > 0
    target = p.log().clamp_min(-12)
    res = torch.tensor(0.0, device=h.device)
    # win share prediction, rank prediction, and deviations from market implied probability
    res += masked_loss(h[:, :, 0], p, valid) * (0.6 if kind != 2 else 0.1)
    for j, beta in enumerate([1.0, 0.80, 0.68]):
        mask = valid & ((pos > j) | (pos < 1))
        truth = (pos == (j + 1)).float()
        truth = truth / truth.sum(1, keepdim=True).clamp(min=1)
        w = 1.0 / (1 + j * 0.4)
        res += (
            w * masked_loss(h[:, :, 1 + j], truth, mask) * (0.25 if kind != 2 else 0.05)
        )
        a = h[:, :, 4] if kind == 1 else h[:, :, 4 + j]
        res += w * masked_loss(a + beta * target, truth, mask)
    if kind == 2:
        # forecast normalized monetary returns using bounded payout targets
        for j in range(2):
            ret = y[:, :, 2 + j].clamp(max=50 if not j else 15)
            pred = h[:, :, 7 + j].clamp(-5, 3)
            res += 0.2 * ((pred.exp() - pred * ret) * valid.float()).sum() / valid.sum()
    else:
        vmask = valid.float()
        t = (pos > 0) & (pos <= 3)
        res += (
            0.2
            * (
                F.binary_cross_entropy_with_logits(
                    h[:, :, 7], t.float(), reduction="none"
                )
                * vmask
            )
            .sum(1)
            .mean()
        )
        pl = (target * 0.88 + 1.25) + h[:, :, 8]
        res += (
            0.2
            * (
                F.binary_cross_entropy_with_logits(pl, t.float(), reduction="none")
                * vmask
            )
            .sum(1)
            .mean()
        )
    return res


def stdframe(df, trainrows):
    # fit only on training data. Missing indicators for last race and major groups.
    col = [c for c in df if c not in ["rid", "yr"]]
    n = len(df)
    V = np.empty((n, len(col) + 10), np.float32)
    for i, c in enumerate(col):
        a = df[c].to_numpy(dtype=np.float32, copy=True)
        if c.startswith("days") or c in [
            "runs",
            "wins",
            "places",
            "experience",
            "priorOdds",
            "j_n",
            "tr_n",
            "team_n",
            "post_n",
            "g_n",
        ]:
            a = np.log1p(np.maximum(0, a))
        z = a[:trainrows]
        if np.isnan(z).all():
            V[:, i] = 0
            continue
        mean = np.nanmean(z)
        sd = np.nanstd(z)
        if sd < 1.0e-7 or not np.isfinite(sd):
            V[:, i] = 0
        else:
            V[:, i] = np.nan_to_num((a - mean) / sd).clip(-4, 4)
    for j, c in enumerate(
        [
            "days",
            "days2",
            "days4",
            "days8",
            "p_kick",
            "p_pace",
            "previousWeight",
            "priorPace",
            "p_time",
            "p2_time",
        ]
    ):
        V[:, len(col) + j] = df[c].isna().to_numpy()
    return V


def batch(folder, lo, hi, span=18):
    start = max(lo - span, 1990)
    years = [y for y in range(start, hi + 1) if not 2016 <= y <= 2018 or y >= lo]
    d = data(folder, start, hi, years)
    d = d[d.n <= 18].reset_index(drop=True)
    assert (
        d.rid.is_monotonic_increasing
        and d.groupby("rid").u.cumcount().add(1).eq(d.u).all()
    )
    ntrain = int((d.yr < lo).sum())
    train = d.iloc[:ntrain][["rid", "u"]]
    y = train.merge(
        labels(folder, start, lo - 1), on=["rid", "u"], how="left", validate="1:1"
    )
    assert y.active.notna().all() and y.rid.equals(train.rid)
    r, idx, iv = np.unique(d.rid.to_numpy(), return_index=True, return_inverse=True)
    nt = (r < lo * 10**12).sum()
    assert (nt > 0) and (nt < len(r))
    ix = d.u.to_numpy().astype(int) - 1
    assert ix.min() >= 0 and ix.max() < 18
    out = d.iloc[ntrain:][["rid", "u", "yr", "n", "track", "cl"]].reset_index(drop=True)
    matrix = stdframe(d, ntrain)
    del d
    gc.collect()
    mv = torch.zeros((len(r), 18), dtype=torch.bool, device=device)
    mv[iv, ix] = True
    inp = torch.zeros((len(r), 18, matrix.shape[1]), dtype=torch.float16, device=device)
    for j in range(0, len(matrix), 50000):
        sl = slice(j, j + 50000)
        inp[iv[sl], ix[sl]] = torch.tensor(
            matrix[sl], dtype=torch.float16, device=device
        )
    del matrix
    tg = np.zeros((nt, 18, 4), dtype=np.float32)
    p = soft(-np.log(y.odds + 0.045), y.rid)
    tg[iv[:ntrain], ix[:ntrain]] = np.column_stack(
        [p, y.pos.fillna(0), y.tansyo.fillna(0) / 100, y.fukusyo.fillna(0) / 100]
    )
    assert np.allclose(tg[:, :, 0].sum(1), 1, atol=0.001)
    print(lo, "prepared", inp.shape, nt)
    return inp, mv, torch.tensor(tg, device=device), out


def train(netdata, kind, epochs, seed, w, attention, drop):
    torch.manual_seed(seed)
    inp, mask, y, base = netdata
    nt = y.shape[0]
    net = SetNet(inp.shape[-1], w, drop, attention).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.05, fused=True)
    saved = []
    for ep in range(1, epochs + 1):
        net.train()
        if ep == epochs * 2 // 3:
            opt.param_groups[0]["lr"] *= 0.3
        running = torch.zeros(1, device=device)
        for j in torch.randperm(nt, device=device).split(256):
            opt.zero_grad(set_to_none=True)
            h = net(inp[j].float(), mask[j])
            loss = loss_fn(h, y[j], kind)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            running += loss.detach()
        if ep in [2, epochs // 3, epochs * 2 // 3, epochs]:
            net.eval()
            with torch.no_grad():
                pred = torch.cat(
                    [
                        net(inp[j : j + 512].float(), mask[j : j + 512])
                        for j in range(nt, len(inp), 512)
                    ]
                )
                pred = (
                    pred
                    - pred.masked_fill(~mask[nt:, :, None], 0).sum(1, keepdim=True)
                    / mask[nt:].sum(1)[:, None, None]
                )
                a = pred[mask[nt:]].cpu().numpy()
                assert np.isfinite(a).all() and len(a) == len(base)
                saved.append(a)
                print(
                    kind,
                    seed,
                    ep,
                    "loss",
                    round(running.item() * 256 / nt, 4),
                    "std",
                    a.std(0).round(2),
                )
    return np.stack(saved)


def fit(folder, lo, hi):
    if not torch.cuda.is_available():
        raise RuntimeError("この計算には CUDA 版の PyTorch が必要です")
    torch.cuda.set_per_process_memory_fraction(0.42)
    if torch.cuda.mem_get_info()[0] < 4 * 2**30:
        raise RuntimeError("GPUの空きを4GiB以上確保してください")
    netdata = batch(folder, lo, hi)
    netdata[-1].to_parquet(folder / f"histnet{lo}.pq", index=False)
    for seed in range(4):
        for kind in range(3):
            path = folder / f"histnet{lo}_{kind}_{seed}.npz"
            a = train(
                netdata, kind, 12, seed + 101, 96 + (seed % 2) * 32, seed % 2 == 1, 0.3
            )
            np.savez_compressed(path, pred=a)
