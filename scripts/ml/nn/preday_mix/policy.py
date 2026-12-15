"""探索で固定した2本の買い目を作る。精算データへの参照は不要。"""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ..preday_value.data import soft
from . import frames
from .runtime import D
from .tote import table
from .train import dev, gpu


def read_predictions(key, year):
    base = pd.read_parquet(D / f"{key}_{year}.pq")
    values = []
    for task in range(3):
        member = []
        for seed in range(4):
            x = np.load(D / f"{key}_{year}_{task}_{seed}.npy", mmap_mode="r")
            member.append(x[:3].mean(0))
        values.append(np.mean(member, 0))
    return base, values


def sequence_signals(key, year):
    """着順ごとの支持率と相対評価。標準化の単位は当日の全登録馬。"""
    b, values = read_predictions(key, year)
    h = np.mean(values, axis=0)
    for j, name in enumerate(("p", "q", "t")):
        b[name] = soft(h[:, j], b.rid)
        deviations = []
        for v in values:
            x = np.log(soft(v[:, j + 3] + h[:, j], b.rid) / b[name])
            g = x.groupby(b.rid // 10**8, sort=False)
            deviations.append(
                (
                    (x - g.transform("mean")) / g.transform("std").clip(lower=1.0e-5)
                ).clip(-4, 4)
            )
        b["edge" + name] = np.mean(deviations, axis=0)
    return b


def tensor(b, values):
    r, iv = np.unique(b.rid.to_numpy(), return_inverse=True)
    x = np.zeros((len(r), 18, *values.shape[1:]), np.float32)
    x[iv, b.u.to_numpy(int) - 1] = values
    return torch.tensor(x, device=dev)


def normalized(price, delta, ok):
    m = F.log_softmax(price.masked_fill(~ok, -1.0e4), dim=1)
    a = F.log_softmax(m + delta, dim=1) - m
    return a.masked_fill(~ok, -1.0e4), m


def combine(signals):
    alpha, m = [torch.stack(group).mean(0) for group in zip(*signals)]
    m = F.log_softmax(m, 1)
    alpha = F.log_softmax(m + alpha, 1) - m
    return alpha.masked_fill(m < -500, -1.0e4), m


def horse_pairs(year, r, frame):
    """2系統の馬連分布をそれぞれ同一枠を含む36通りに合算する。"""
    i, j = table("umaren").T
    signals = []
    for span in (6, 10):
        b = sequence_signals(f"soatf{span}", year)
        races = np.unique(b.rid)
        if span == 6:
            ref = b[["rid", "u"]]
        elif not ref.equals(b[["rid", "u"]]):
            raise ValueError("出走馬の順序が異なります")
        logq = tensor(b, b.q.to_numpy()).clamp_min(1.0e-6).log()
        rel = tensor(b, b.edgep.to_numpy())
        mask = tensor(b, b.n.to_numpy()) > 0
        signals.append(
            normalized(
                logq[:, i] + logq[:, j],
                0.34 * (rel[:, i] + rel[:, j]),
                mask[:, i] & mask[:, j],
            )
        )
    alpha, m = combine(signals)
    rows = np.searchsorted(races, r)
    if not np.array_equal(races[rows], r):
        raise ValueError("枠連対象レースが欠けています")
    indices = frames.lookup[frame[:, i] - 1, frame[:, j] - 1]

    def aggregate(logp):
        z = np.zeros((len(r), 36), np.float64)
        np.add.at(
            z, (np.arange(len(r))[:, None], indices), logp.exp().cpu().numpy()[rows]
        )
        return np.log(z + 1.0e-12)

    lm = aggregate(m)
    return lm, aggregate(m + alpha) - lm


def day_rank(scores, days):
    """同点は入力順（レースID、組み合わせ昇順）で決める。"""
    groups = pd.Series(scores).groupby(days)
    return (
        groups.rank(method="first", ascending=False).to_numpy() - 1
    ) / groups.transform("size").to_numpy()


def frame_picks(year):
    with np.load(D / "waku_labels.npz") as lab:
        r = np.load(D / f"frame_{year}_r.npy")
        i = np.searchsorted(lab["rid"], r)
        mask = lab["valid"][i]
        if not np.array_equal(lab["rid"][i], r):
            raise ValueError("枠情報欠落")
        frame = lab["frame"][i]

    def norm(z):
        v = np.where(mask, z, -1.0e4)
        return v - np.log(np.exp(v).sum(1, keepdims=True))

    vals = []
    for span in (6, 10):
        t = np.mean(
            [
                np.load(D / f"frame{span}_{year}_{j}_{k}.npy").mean(0)
                for j in range(4)
                for k in range(3)
            ],
            0,
        )
        lm = norm(t[:, :, 0])
        vals.append((lm, norm(lm + t[:, :, 1]) - lm))
    vals.append(horse_pairs(year, r, frame))
    m, edge = np.mean(vals, 0)
    q = frames.frac(np.where(mask, np.exp(m), 0))
    z, t = np.nonzero(mask)
    keep = day_rank((edge - 0.05 * m)[z, t], r[z] // 10**8) < 0.10
    a, b = z[keep], t[keep]
    units = 5 * np.rint(200 * q[a, b]).clip(1, 30).astype(int)
    return tickets(r[a], "wakuren", np.stack([frames.A[b], frames.B[b]], 1), units)


def tickets(rid, bet, ids, units):
    return pd.DataFrame(
        {
            "rid": rid,
            "bet_type": bet,
            "combination": ["-".join(f"{i:02d}" for i in row + 1) for row in ids],
            "units": units,
        }
    )


def trifecta_stakes(q, rank):
    return (
        np.rint(np.minimum(10, 12000 * q * 0.5) * (0.1 + 1 - rank / 0.0025))
        .clip(0, 10)
        .astype(int)
    )


def trifecta_picks(year):
    base, values = read_predictions("jrbothoatfl10", year)
    b = sequence_signals("soatfl6", year)
    if not b[["rid", "u"]].equals(base[["rid", "u"]]):
        raise ValueError("出走馬の順序が異なります")
    r = np.unique(b.rid)
    h = [tensor(b, z) for z in values]
    valid = tensor(b, b.n.to_numpy()) > 0
    p = [tensor(b, b[k].to_numpy()).clamp_min(1.0e-6).log() for k in "pqt"]
    rel = [tensor(b, b["edge" + k].to_numpy()) for k in "pqt"]
    grid = table("sanrentan")
    ids = torch.tensor(grid.T, device=dev)
    _, starts = np.unique(r // 10**8, return_index=True)
    offsets = np.r_[starts, len(r)]
    selected = []
    # 最終日のレース数が変わっても順位と購入額は開催日内だけで算出する。
    for start in range(0, len(starts), 12):
        end = min(start + 12, len(starts))
        lo, hi = offsets[start], offsets[end]
        ok = valid[lo:hi, ids[0]] & valid[lo:hi, ids[1]] & valid[lo:hi, ids[2]]

        def factors(offset, lo=lo, hi=hi):
            return torch.stack(
                [sum(v[lo:hi, u, offset + j] for j, u in enumerate(ids)) for v in h]
            ).mean(0)

        first = normalized(factors(0), factors(3), ok)
        second = normalized(
            sum(x[lo:hi, u] for x, u in zip(p, ids)),
            0.34 * sum(x[lo:hi, u] for x, u in zip(rel, ids)),
            ok,
        )
        a, m = combine([first, second])
        for day in range(start, end):
            i, j = offsets[day : day + 2]
            x = a[i - lo : j - lo].flatten()
            q = m[i - lo : j - lo].flatten()
            n = int((q > -500).sum())
            if not n:
                continue
            scores, pick = torch.topk(x + 0.10 * q, min(n, int(n * 0.01) + 17))
            pos = pick.cpu().numpy()
            rank = np.arange(len(pos)) / n
            order = np.lexsort((pos, -scores.cpu().numpy()))[rank < 0.0025]
            units = trifecta_stakes(
                np.exp(q[pick].cpu().numpy()[order]), rank[: len(order)]
            )
            race, tick = np.divmod(pos[order], len(grid))
            keep = units > 0
            selected.append(
                tickets(r[i + race[keep]], "sanrentan", grid[tick[keep]], units[keep])
            )
    return pd.concat(selected, ignore_index=True)


def predict(year):
    gpu()
    z = pd.concat([frame_picks(year), trifecta_picks(year)], ignore_index=True)
    return z.sort_values(["rid", "bet_type", "combination"], ignore_index=True)
