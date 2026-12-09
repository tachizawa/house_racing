"""NN 探索の共通部品（特徴量表の読み込み・前処理・レース単位のテンソル・モデル・学習・評価・時刻ガード）。

前処理は学習期間の行だけで fit する。結果の列（rows.parquet）は損失と評価にだけ使い、入力には入れない。
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, time as dtime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
TABLE = ROOT / "data/ml/explore/nn"
MAXH = 18


# ---------------------------------------------------------------- 時刻ガード
# 既定では無効。GPU を他の処理と分け合う時間帯があるときだけ環境変数で指定する:
#   KEIBA_NN_GPU_BLOCK="08:45-10:00"  この時間帯は GPU で学習しない（学習中なら種を捨てて待ち、明けたらやり直す）
#                                     日をまたぐ指定（"23:00-01:00"）もできる。学習中はバッチごとに確かめる
def _hm(text: str) -> dtime:
    h, m = text.strip().split(":")
    return dtime(int(h), int(m))


def gpu_blocked(now: datetime | None = None) -> bool:
    spec = os.environ.get("KEIBA_NN_GPU_BLOCK", "").strip()
    if not spec:
        return False
    lo, hi = (_hm(x) for x in spec.split("-"))
    t = (now or datetime.now()).time()
    if lo <= hi:
        return lo <= t < hi
    return t >= lo or t < hi       # 日をまたぐ時間帯


def wait_until_gpu_free(log=print) -> None:
    while gpu_blocked():
        log("GPU 使用不可の時間帯（KEIBA_NN_GPU_BLOCK）。待機中…")
        time.sleep(120)


class Interrupted(RuntimeError):
    """GPU 使用不可の時間帯に入って学習を中断した。"""



# ---------------------------------------------------------------- 読み込み
def load_table(columns: list[str] | None = None, add: list[str] | None = None):
    """add: 追加の特徴量ファイル名（例 "h2h" → h2h.parquet。行は rows と同じ順）。数値の列として足す。"""
    meta = json.loads((TABLE / "meta.json").read_text(encoding="utf-8"))
    rows = pd.read_parquet(TABLE / "rows.parquet")
    feats = pd.read_parquet(TABLE / "features.parquet", columns=columns)
    for name in add or []:
        extra = pd.read_parquet(TABLE / f"{name}.parquet")
        assert len(extra) == len(feats)
        for c in extra.columns:
            if c in feats.columns:
                raise ValueError(f"{name}.parquet の列 {c} は表に既にある（同じ入力が二重になる）")
            # 文字列の列（ids の id_*）はカテゴリ（埋め込み）、それ以外は数値
            is_num = pd.api.types.is_numeric_dtype(extra[c])
            feats[c] = extra[c].to_numpy() if is_num else extra[c].astype(str).to_numpy()
            (meta["num"] if is_num else meta["cat"]).append(c)
    rows["race_date"] = pd.to_datetime(rows["race_date"])
    return rows, feats, meta


def year_mask(rows: pd.DataFrame, start: str, end: str) -> np.ndarray:
    d = rows["race_date"]
    return ((d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))
            & rows["has_result"].astype(bool)).to_numpy()


# ---------------------------------------------------------------- 前処理
@dataclass
class Prep:
    num_cols: list[str]
    cat_cols: list[str]
    lo: np.ndarray = None
    hi: np.ndarray = None
    mu: np.ndarray = None
    sd: np.ndarray = None
    flag_cols: list[int] = field(default_factory=list)
    vocab: list[dict] = field(default_factory=list)

    def fit(self, feats: pd.DataFrame, mask: np.ndarray) -> "Prep":
        X = feats.loc[mask, self.num_cols].to_numpy(dtype=np.float32)
        self.lo = np.nanpercentile(X, 0.5, axis=0)
        self.hi = np.nanpercentile(X, 99.5, axis=0)
        Xc = np.clip(X, self.lo, self.hi)
        self.mu = np.nanmean(Xc, axis=0)
        self.sd = np.nanstd(Xc, axis=0)
        self.sd[~np.isfinite(self.sd) | (self.sd < 1e-6)] = 1.0
        self.mu[~np.isfinite(self.mu)] = 0.0
        self.lo[~np.isfinite(self.lo)] = 0.0
        self.hi[~np.isfinite(self.hi)] = 0.0
        miss = np.isnan(X).mean(axis=0)
        self.flag_cols = [i for i, m in enumerate(miss) if 0.005 < m < 0.995]
        self.vocab = []
        for c in self.cat_cols:
            vc = feats.loc[mask, c].astype(str).value_counts()
            vc = vc[vc >= 20]
            self.vocab.append({v: i + 1 for i, v in enumerate(vc.index)})
        return self

    def transform(self, feats: pd.DataFrame, idx: np.ndarray):
        X = feats.loc[idx, self.num_cols].to_numpy(dtype=np.float32)
        nan = np.isnan(X)
        Xc = (np.clip(X, self.lo, self.hi) - self.mu) / self.sd
        Xc[nan] = 0.0
        flags = nan[:, self.flag_cols].astype(np.float32)
        num = np.concatenate([Xc, flags], axis=1).astype(np.float32)
        cats = np.zeros((len(idx), len(self.cat_cols)), dtype=np.int64)
        for j, (c, voc) in enumerate(zip(self.cat_cols, self.vocab)):
            cats[:, j] = feats.loc[idx, c].astype(str).map(voc).fillna(0).to_numpy(dtype=np.int64)
        return num, cats

    @property
    def n_num(self) -> int:
        return len(self.num_cols) + len(self.flag_cols)

    @property
    def cat_sizes(self) -> list[int]:
        return [len(v) + 1 for v in self.vocab]


# ---------------------------------------------------------------- レース単位のテンソル
@dataclass
class RaceBatch:
    num: torch.Tensor      # [R, H, Dn]
    cat: torch.Tensor      # [R, H, Dc]
    mask: torch.Tensor     # [R, H] bool（実在する馬）
    rel: torch.Tensor      # [R, H] 関連度（1着3/2着2/3着1/他0）
    top3: torch.Tensor     # [R, H] 3着以内
    row: np.ndarray        # [R, H] 元の行番号（-1 は空き）
    race_ids: np.ndarray
    seq: torch.Tensor | None = None   # [R, H, K, Ds] float16（過去走の系列）
    rank: torch.Tensor | None = None  # [R, H] 着順（中止・失格・結果なしは 99）
    wseq: torch.Tensor | None = None  # [R, H, Kw, Dw] float16（調教の系列）
    mkt: torch.Tensor | None = None   # [R, H] 市場の P(3着以内)（学習の目標だけに使う。無い馬は NaN）


def make_races(rows: pd.DataFrame, feats: pd.DataFrame, prep: Prep, mask: np.ndarray,
               seq: np.ndarray | None = None, wseq: np.ndarray | None = None) -> RaceBatch:
    idx = np.flatnonzero(mask)
    sub = rows.iloc[idx]
    order = np.lexsort((sub["umaban"].astype(str).to_numpy(), sub["race_id"].to_numpy()))
    idx = idx[order]
    sub = rows.iloc[idx]
    num, cat = prep.transform(feats, idx)
    rid = sub["race_id"].to_numpy()
    if len(rid):
        starts = np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]])
        ends = np.r_[starts[1:], len(rid)]
    else:                       # 該当する行が無い（空のレースの組を返す）
        starts = ends = np.zeros(0, np.int64)
    R = len(starts)
    H = MAXH
    N = np.zeros((R, H, num.shape[1]), np.float32)
    C = np.zeros((R, H, cat.shape[1]), np.int64)
    M = np.zeros((R, H), bool)
    REL = np.zeros((R, H), np.float32)
    T3 = np.zeros((R, H), np.float32)
    ROW = -np.ones((R, H), np.int64)
    rel = sub["relevance"].to_numpy(dtype=np.float32)
    t3 = np.nan_to_num(sub["target_top3"].to_numpy(dtype=np.float32))
    rk = pd.to_numeric(sub["result_rank"], errors="coerce").to_numpy(dtype=np.float32)
    rk = np.where((rel > 0) | ((t3 == 0) & (rk > 3)), rk, 99.0)   # 中止・失格（target_top3=0 で着順≦3）も 99
    rk = np.nan_to_num(rk, nan=99.0)
    RK = np.full((R, H), 99.0, np.float32)
    for r, (s, e) in enumerate(zip(starts, ends)):
        n = min(e - s, H)
        N[r, :n] = num[s:s + n]
        C[r, :n] = cat[s:s + n]
        M[r, :n] = True
        REL[r, :n] = rel[s:s + n]
        RK[r, :n] = rk[s:s + n]
        T3[r, :n] = t3[s:s + n]
        ROW[r, :n] = idx[s:s + n]
    S = None
    if seq is not None:
        S = np.zeros((R, H) + seq.shape[1:], np.float16)
        ok = ROW >= 0
        S[ok] = seq[ROW[ok]]
        S = torch.from_numpy(S)
    W = None
    if wseq is not None:
        W = np.zeros((R, H) + wseq.shape[1:], np.float16)
        okw = ROW >= 0
        W[okw] = wseq[ROW[okw]]
        W = torch.from_numpy(W)
    return RaceBatch(torch.from_numpy(N), torch.from_numpy(C), torch.from_numpy(M),
                     torch.from_numpy(REL), torch.from_numpy(T3), ROW, rid[starts], S,
                     torch.from_numpy(RK), W)


# ---------------------------------------------------------------- 過去走の系列
# seqx: 各過去走に足す「その過去のレースの時点の」特徴量（表の行）。base は 18列 ＋ 出走馬の平均 4列
SEQX_COLS = ["rel_f_pf_ewm_diff", "rel_f_pf_ewm_pct", "rel_s_fig_best5_pct", "rel_s_fig_best5_diff",
             "rel_h_jockey_ae_diff", "rel_h_jockey_ae_recent_diff", "rel_o_str_mean3_diff",
             "x_rel_x_fig_ewm_pct", "rel_f_margin_mean3_pct", "s_fig_best5", "f_pf_ewm",
             "f_log_runs", "h_jockey_ae", "h_trainer_ae", "f_days_since", "t_oi_z", "t_best14_l1_rpct",
             "c_futan_rel"]
FLD_COLS = ("s_fig_best5", "f_pf_ewm", "h_jockey_ae", "o_str_mean3")   # レースの出走馬の平均（_fld_<列>）


def load_seq(rows: pd.DataFrame, feats: pd.DataFrame, tr_m: np.ndarray, *, seqfile: str = "seq",
             seqx: bool = False, seqx_set: str = "base", num: list[str] = (), drops: list[str] = (),
             log=print) -> np.ndarray:
    """過去走の系列（<seqfile>.npy）を学習期間の行で標準化する。seqx なら各過去走に表の行の特徴量を足す。

    run_nn.py（--seq [--seqx]）と run_ft.py・fwd_predict.py（--seq --seqx base）の共通の前処理。
    drops（列の接頭辞）に当たる列は seqx にも入れない。num は seqx_set="big" の列の元（drops を除いた数値列）。
    """
    seq = np.load(TABLE / f"{seqfile}.npy").astype(np.float32)
    v = seq[tr_m][..., 0] > 0.5           # 学習期間の行の、実在する過去走だけで標準化
    vals = seq[tr_m][v]
    mu, sd = vals.mean(0), vals.std(0)
    mu[0], sd[0] = 0.0, 1.0
    sd[sd < 1e-6] = 1.0
    valid = seq[..., :1] > 0.5
    seq = np.where(valid, (seq - mu) / sd, 0.0).astype(np.float16)
    seq[..., 0] = valid[..., 0]
    if seqx:
        def dropped(c: str) -> bool:
            return any(c.startswith(p) for p in drops)

        # 過去走のレースの「その時点の」特徴量（表の行。過去走の日の as-of）と、そのレースの出走馬の平均
        race = rows["race_id"].to_numpy()
        fld = {f"_fld_{c}": pd.Series(feats[c].to_numpy()).groupby(race).transform("mean").to_numpy()
               for c in FLD_COLS if not dropped(c)}
        base = [c for c in SEQX_COLS if not dropped(c)]
        if seqx_set == "big":
            ped = ("rel_stx", "rel_st_", "rel_par", "rel_brd")
            big = [c for c in num if (c.startswith(("rel_", "x_rel_", "x_gap3_", "x_gapmax_"))
                                      or c.endswith(("_rpct", "_rdiff", "_gap3")))
                   and not c.startswith(ped) and not dropped(c)]
            xcols = list(dict.fromkeys(base + big)) + list(fld)
        elif seqx_set == "base":
            xcols = base + list(fld)
        else:
            raise ValueError(f"seqx_set は base / big: {seqx_set}")
        log(f"seqx {len(xcols)} columns")
        X = np.column_stack([feats[c].to_numpy(dtype=np.float32) if c in feats else fld[c]
                             for c in xcols]).astype(np.float32)
        lo, hi = np.nanpercentile(X[tr_m], [0.5, 99.5], axis=0)
        Xc = np.clip(X, lo, hi)
        mu, sd = np.nanmean(Xc[tr_m], 0), np.nanstd(Xc[tr_m], 0)
        sd[~(sd > 1e-6)] = 1.0
        Z = np.nan_to_num((Xc - mu) / sd).astype(np.float32)
        sf = TABLE / f"{seqfile}_src.npy"
        src = np.load(sf if sf.exists() else TABLE / "seq_src.npy")
        assert src.shape[1] == seq.shape[1], (src.shape, seq.shape)
        has = (src >= 0)[..., None]
        ext = np.where(has, Z[np.maximum(src, 0)], 0.0).astype(np.float16)
        seq = np.concatenate([seq, has.astype(np.float16), ext], axis=-1)
        del X, Xc, Z, ext
    log(f"seq {seq.shape}")
    return seq


# ---------------------------------------------------------------- モデル
class RaceModel(nn.Module):
    def __init__(self, n_num: int, cat_sizes: list[int], d: int = 256, layers: int = 2,
                 heads: int = 8, dropout: float = 0.2, emb: int = 8, attn: bool = True,
                 seq_dim: int = 0, seq_k: int = 10, ds: int = 64, seq_layers: int = 2,
                 wseq_dim: int = 0, wseq_k: int = 10, dw: int = 32):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(s, emb) for s in cat_sizes])
        din = n_num + emb * len(cat_sizes)
        self.seq_dim = seq_dim
        if seq_dim:
            self.seq_in = nn.Sequential(nn.Linear(seq_dim, ds), nn.GELU(), nn.Linear(ds, ds))
            self.seq_pos = nn.Parameter(torch.zeros(seq_k + 1, ds))
            self.seq_cls = nn.Parameter(torch.zeros(1, 1, ds))
            sl = nn.TransformerEncoderLayer(ds, 4, 2 * ds, dropout, batch_first=True,
                                            activation="gelu", norm_first=True)
            self.seq_enc = nn.TransformerEncoder(sl, seq_layers, enable_nested_tensor=False)
            self.seq_out = nn.LayerNorm(ds)
            din += ds
        self.wseq_dim = wseq_dim
        if wseq_dim:
            self.w_in = nn.Sequential(nn.Linear(wseq_dim, dw), nn.GELU(), nn.Linear(dw, dw))
            self.w_pos = nn.Parameter(torch.zeros(wseq_k + 1, dw))
            self.w_cls = nn.Parameter(torch.zeros(1, 1, dw))
            wl = nn.TransformerEncoderLayer(dw, 4, 2 * dw, dropout, batch_first=True,
                                            activation="gelu", norm_first=True)
            self.w_enc = nn.TransformerEncoder(wl, 2, enable_nested_tensor=False)
            self.w_out = nn.LayerNorm(dw)
            din += dw
        self.inp = nn.Sequential(
            nn.Dropout(dropout * 0.5), nn.Linear(din, 2 * d), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * d, d), nn.LayerNorm(d))
        self.attn = attn
        if attn and layers > 0:
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True,
                                               activation="gelu", norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        else:
            self.enc = None
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d, 1))

    def encode_seq(self, seq):
        R, H, K, D = seq.shape
        x = seq.reshape(R * H, K, D).float()
        valid = x[..., 0] > 0.5                       # 列0 = valid
        t = self.seq_in(x)
        t = torch.cat([self.seq_cls.expand(R * H, 1, -1), t], 1) + self.seq_pos
        pad = torch.cat([torch.zeros(R * H, 1, dtype=torch.bool, device=x.device), ~valid], 1)
        z = self.seq_enc(t, src_key_padding_mask=pad)
        return self.seq_out(z[:, 0]).reshape(R, H, -1)

    def encode_wseq(self, wseq):
        R, H, K, D = wseq.shape
        x = wseq.reshape(R * H, K, D).float()
        valid = x[..., 0] > 0.5
        t = torch.cat([self.w_cls.expand(R * H, 1, -1), self.w_in(x)], 1) + self.w_pos
        pad = torch.cat([torch.zeros(R * H, 1, dtype=torch.bool, device=x.device), ~valid], 1)
        z = self.w_enc(t, src_key_padding_mask=pad)
        return self.w_out(z[:, 0]).reshape(R, H, -1)

    def forward(self, num, cat, mask, seq=None, wseq=None):
        parts = [num] + [e(cat[..., j]) for j, e in enumerate(self.embs)]
        if self.seq_dim:
            parts.append(self.encode_seq(seq))
        if self.wseq_dim:
            parts.append(self.encode_wseq(wseq))
        h = self.inp(torch.cat(parts, dim=-1))
        if self.enc is not None:
            z = self.enc(h, src_key_padding_mask=~mask)
        else:
            m = mask.unsqueeze(-1).float()
            z = (h * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
            z = z.expand_as(h)
        s = self.head(torch.cat([h, z], dim=-1)).squeeze(-1)
        return s.masked_fill(~mask, -1e4)


# ---------------------------------------------------------------- 損失
def pl_top3_loss(s, rel, mask):
    """Plackett-Luce の上位3着の対数尤度（1着→2着→3着の順に、残りの馬から選ばれる）。"""
    loss = 0.0
    avail = mask.clone()
    cnt = 0
    for place, r in ((0, 3.0), (1, 2.0), (2, 1.0)):
        tgt = (rel == r) & avail
        has = tgt.any(1)
        logits = s.masked_fill(~avail, -1e4)
        lse = torch.logsumexp(logits, dim=1)
        # 同着は該当馬の logsumexp
        num = torch.logsumexp(s.masked_fill(~tgt, -1e4), dim=1)
        loss = loss + ((lse - num) * has).sum()
        cnt += has.sum()
        avail = avail & ~tgt
    return loss / cnt.clamp(min=1)


def pl_full_loss(s, rank, mask):
    """完走馬の着順全体の Plackett-Luce 対数尤度（中止・失格は最後にまとめて扱い、選ぶ対象にしない）。

    着順で並べ、各位置で「その馬 vs まだ選ばれていない全馬（中止も含む）」の softmax。同着は近似（並び順のまま）。
    """
    key = torch.where(mask, rank, torch.full_like(rank, 1e4))
    order = torch.argsort(key, dim=1)
    ss = torch.gather(s, 1, order)
    rk = torch.gather(key, 1, order)
    fin = rk < 99
    # 後ろからの logcumsumexp（その位置以降の全馬）
    m = torch.gather(mask, 1, order)
    ss_m = ss.masked_fill(~m, -1e4)
    tail = torch.flip(torch.logcumsumexp(torch.flip(ss_m, [1]), 1), [1])
    ll = (ss - tail) * fin
    return -(ll.sum(1) / fin.sum(1).clamp(min=1)).mean()


def listnet_top3_loss(s, top3, mask):
    tgt = top3 * mask
    p = tgt / tgt.sum(1, keepdim=True).clamp(min=1)
    logp = F.log_softmax(s.masked_fill(~mask, -1e4), dim=1)
    return -(p * logp).sum(1).mean()


def expected_hits(s, top3, mask, tau: float = 1.0):
    """方策 = Plackett-Luce(softmax(s/τ)) で3頭を順に選ぶときの的中数の期待値（厳密、[B]）。

    P(i が3頭に入る) = p_i [1 + Σ_j p_j/(1−p_j) + Σ_{j≠k} p_j p_k /((1−p_j)(1−p_j−p_k))]（j,k ≠ i）。
    方策勾配を標本なしで正確に出せる（REINFORCE の分散が 0 の版）。
    """
    p = torch.softmax((s / tau).masked_fill(~mask, -1e4), dim=1) * mask       # [B,H]
    H = p.shape[1]
    eye = torch.eye(H, dtype=torch.bool, device=s.device)
    q1 = p / (1 - p).clamp(min=1e-6)                                         # p_j/(1-p_j)
    # 2番目に i: Σ_{j≠i} p_j * p_i/(1-p_j)
    second = (q1.unsqueeze(1) * (~eye)).sum(-1)                              # [B,i]
    # 3番目に i: Σ_{j≠k, j,k≠i} p_j/(1-p_j) * p_k/(1-p_j-p_k)
    pj = p.unsqueeze(2)                                                      # [B,j,1]
    pk = p.unsqueeze(1)                                                      # [B,1,k]
    rest = (1 - pj - pk).clamp(min=1e-6)
    t = q1.unsqueeze(2) * pk / rest                                          # [B,j,k]
    t = t * (~eye)                                                           # j≠k
    tot = t.sum((1, 2))                                                      # 全 j,k
    # i が j か k に含まれる項を引く
    row = t.sum(2)                                                           # j=i の項 [B,i]
    col = t.sum(1)                                                           # k=i の項 [B,i]
    third = tot.unsqueeze(1) - row - col
    pin = p * (1 + second + third)
    return (pin * top3 * mask).sum(1)


def bce_loss(s, top3, mask, bias):
    l = F.binary_cross_entropy_with_logits(s + bias, top3, reduction="none")
    return (l * mask).sum() / mask.sum()


# ---------------------------------------------------------------- 評価
def hits_at3(score: np.ndarray, top3: np.ndarray, mask: np.ndarray) -> np.ndarray:
    s = np.where(mask, score, -np.inf)
    pick = np.argsort(-s, axis=1, kind="stable")[:, :3]
    return np.take_along_axis(top3, pick, axis=1).sum(1)


def predict(model, rb: RaceBatch, device, bs: int = 1024) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rb.mask), bs):
            sl = slice(i, i + bs)
            sq = rb.seq[sl].to(device) if rb.seq is not None else None
            wq = rb.wseq[sl].to(device) if rb.wseq is not None else None
            out.append(model(rb.num[sl].to(device), rb.cat[sl].to(device),
                             rb.mask[sl].to(device), sq, wq).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, MAXH), np.float32)   # 空のレースの組


@dataclass
class TrainCfg:
    d: int = 256
    layers: int = 2
    heads: int = 8
    dropout: float = 0.2
    attn: bool = True
    lr: float = 1e-3
    wd: float = 1e-4
    epochs: int = 40
    bs: int = 128
    loss: str = "pl+bce"
    patience: int = 8
    seed: int = 0
    ds: int = 64
    seq_layers: int = 2
    tau: float = 1.0
    pretrain_epochs: int = 0
    es_metric: str = "hits"
    fixed: bool = False


def pretrain_seq(model: "RaceModel", pre: dict, device, epochs: int, log=print, bs: int = 2048):
    """系列のエンコーダだけを「過去走 → その走りの着順の割合・3着以内」で事前学習する（行単位）。

    pre = {"seq": [N,K,D] float16, "rank": [N] 0〜1, "top3": [N]}。学習期間の終わりより前の行だけを渡すこと。
    """
    head = nn.Sequential(nn.Linear(model.seq_out.normalized_shape[0], 64), nn.GELU(),
                         nn.Linear(64, 2)).to(device)
    params = [*model.seq_in.parameters(), model.seq_pos, model.seq_cls, *model.seq_enc.parameters(),
              *model.seq_out.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01)
    X = torch.from_numpy(pre["seq"])
    y = torch.from_numpy(np.stack([pre["rank"], pre["top3"]], 1).astype(np.float32))
    N = len(X)
    gen = torch.Generator().manual_seed(0)
    for ep in range(epochs):
        if gpu_blocked():
            raise Interrupted()
        model.train()
        perm = torch.randperm(N, generator=gen)
        tot = 0.0
        for i in range(0, N, bs):
            if gpu_blocked():
                raise Interrupted()
            b = perm[i:i + bs]
            z = model.encode_seq(X[b].to(device).unsqueeze(1)).squeeze(1)
            out = head(z)
            yy = y[b].to(device)
            loss = F.mse_loss(torch.sigmoid(out[:, 0]), yy[:, 0]) +                 F.binary_cross_entropy_with_logits(out[:, 1], yy[:, 1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        log(f"pretrain ep {ep} loss {tot / N:.4f} ({N} rows)")


def train_model(cfg: TrainCfg, prep: Prep, tr: RaceBatch, va: RaceBatch, device, log=print,
                ckpt: Path | None = None, pre: dict | None = None):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    seq_dim = tr.seq.shape[-1] if tr.seq is not None else 0
    seq_k = tr.seq.shape[-2] if tr.seq is not None else 10
    model = RaceModel(prep.n_num, prep.cat_sizes, cfg.d, cfg.layers, cfg.heads, cfg.dropout,
                      attn=cfg.attn, seq_dim=seq_dim, seq_k=seq_k, ds=cfg.ds,
                      seq_layers=cfg.seq_layers,
                      wseq_dim=tr.wseq.shape[-1] if tr.wseq is not None else 0,
                      wseq_k=tr.wseq.shape[-2] if tr.wseq is not None else 10).to(device)
    if pre is not None and cfg.pretrain_epochs > 0:
        pretrain_seq(model, pre, device, cfg.pretrain_epochs, log=log)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    R = len(tr.mask)
    steps = cfg.epochs * math.ceil(R / cfg.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps,
                                                pct_start=0.1)
    bias = math.log(3 / 11)
    best, best_state, bad = -1.0, None, 0
    best_crit = -float("inf")
    va_mask = va.mask.numpy()
    va_t3 = va.top3.numpy()
    gen = torch.Generator().manual_seed(cfg.seed)
    for ep in range(cfg.epochs):
        if gpu_blocked():
            # 途中のモデルを完走扱いにしない（呼び出し側が 10:00 以降にこの種をやり直す）
            log("GPU 使用不可の時間帯に入ったので、この種を捨てて中断する")
            raise Interrupted()
        model.train()
        perm = torch.randperm(R, generator=gen)
        tot = 0.0
        for i in range(0, R, cfg.bs):
            if gpu_blocked():
                log("GPU 使用不可の時間帯に入ったので、この種を捨てて中断する")
                raise Interrupted()
            b = perm[i:i + cfg.bs]
            num, cat, m = tr.num[b].to(device), tr.cat[b].to(device), tr.mask[b].to(device)
            rel, t3 = tr.rel[b].to(device), tr.top3[b].to(device)
            sq = tr.seq[b].to(device) if tr.seq is not None else None
            wq = tr.wseq[b].to(device) if tr.wseq is not None else None
            s = model(num, cat, m, sq, wq)
            if cfg.loss == "pl":
                loss = pl_top3_loss(s, rel, m)
            elif cfg.loss == "listnet":
                loss = listnet_top3_loss(s, t3, m)
            elif cfg.loss == "pl+bce":
                loss = pl_top3_loss(s, rel, m) + bce_loss(s, t3, m, bias)
            elif cfg.loss.startswith("pl+bce+full"):
                # 例 "pl+bce+full0.3": 4着以下も含めた着順全体の PL を重み 0.3 で足す
                w = float(cfg.loss[len("pl+bce+full"):] or 0.3)
                rk = tr.rank[b].to(device)
                loss = pl_top3_loss(s, rel, m) + bce_loss(s, t3, m, bias) + w * pl_full_loss(s, rk, m)
            elif cfg.loss.startswith("pl+bce+eh"):
                # 例 "pl+bce+eh1.0": 期待的中数を重み 1.0 で最大化（PL+BCE は形を保つ正則化）
                w = float(cfg.loss[len("pl+bce+eh"):] or 1.0)
                loss = (pl_top3_loss(s, rel, m) + bce_loss(s, t3, m, bias)
                        - w * expected_hits(s, t3, m, cfg.tau).mean())
            elif cfg.loss.startswith("pl+bce+mkt"):
                # 例 "pl+bce+mkt1.0": 市場の P(3着以内) を柔らかい目標にした BCE を重み 1.0 で足す（オッズのあるレースだけ）
                w = float(cfg.loss[len("pl+bce+mkt"):] or 1.0)
                if tr.mkt is None:
                    # 市場の確率を入れていた run_mkt.py は削除した（上乗せなし）。make_races は mkt を作らない
                    raise ValueError("pl+bce+mkt の損失には RaceBatch.mkt（市場の P(3着以内)）が要るが、入っていない")
                loss = pl_top3_loss(s, rel, m) + bce_loss(s, t3, m, bias)
                mk = tr.mkt[b].to(device)
                ok = m & ~torch.isnan(mk)
                if ok.any():
                    loss = loss + w * F.binary_cross_entropy_with_logits(s[ok] + bias, mk[ok])
            elif cfg.loss == "listnet+bce":
                loss = listnet_top3_loss(s, t3, m) + bce_loss(s, t3, m, bias)
            else:
                raise ValueError(cfg.loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        sc = predict(model, va, device)
        h = hits_at3(sc, va_t3, va_mask).mean()
        if cfg.es_metric == "loss":
            # 検証の PL（上位3着）＋ BCE の損失。的中数より滑らかなので、エポックの選び方の揺れが小さい
            st = torch.from_numpy(sc)
            vl = (pl_top3_loss(st, va.rel, va.mask) + bce_loss(st, va.top3, va.mask, bias)).item()
            crit = -vl
        else:
            vl, crit = float("nan"), h
        log(f"ep {ep:3d} loss {tot / R:.4f} valid hits {h:.4f} valid loss {vl:.4f}")
        if cfg.fixed:
            # early stopping なし: 最後のエポックの重みを使う（OneCycle で学習率は 0 まで下がる）
            best = h
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            continue
        if crit > best_crit + 1e-6:
            best_crit, bad = crit, 0
            best = h
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ckpt is not None:
                torch.save(best_state, ckpt)
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, best
