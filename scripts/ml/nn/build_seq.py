"""馬ごとの生の過去走の系列（直近 K 走）を作る。行は特徴量表（rows.parquet）と同じ順。

各行（予想する出走）について、同じ馬の**その日より前**の出走を新しい順に K 本並べる。
過去走の値はその過去のレースの結果だけから作る（そのレースの他の出走馬の値も、そのレースが
終わった後の値なので予想する日より前）。タイム指数の基準タイムは 2004〜2008年（学習開始の
2014年より前）の結果だけから作る。

検査: 無作為の日 D について、D より後の行を捨て D の結果を消した入力で作り直し、D の行の系列が
一致することを確かめる（--check）。

出力 data/ml/explore/nn/<NAME>.npy（float16 [N, K, D]）と <NAME>_meta.json。NAME の既定は seq2（馬場差 var / fig_adj を含む版）。
最終確認の NN（run_nn.py / run_ft.py が既定で読む seq.npy）は `--no-var --name seq` で作った 38値の版。
過去走の値の欠損は 0 で埋める（学習済みのモデルがこの入力で学習しているので、欠損の印の列は足していない）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
# 別の場所に作るときは KEIBA_NN_OUT（出力先）と KEIBA_SEQ_DS（runners.parquet）で差し替える
OUT = Path(os.environ.get("KEIBA_NN_OUT") or ROOT / "data/ml/explore/nn")
DS = Path(os.environ.get("KEIBA_SEQ_DS") or ROOT / "data/ml/datasets/20261107T221221Z/runners.parquet")
K = 10
# 例: python build_seq.py --k 20 --name seq20 → seq20.npy / seq20_src.npy（既定は seq2 として K=10）
_args = sys.argv[1:]
if "--k" in _args:
    K = int(_args[_args.index("--k") + 1])
NAME = _args[_args.index("--name") + 1] if "--name" in _args else "seq2"
# --no-var: 馬場差（var / fig_adj）を足す前の 38値の版（seq.npy、最終確認に使った NN の入力）を作る
NO_VAR = "--no-var" in _args
COLS = ["race_id", "race_date", "jyo_cd", "kyori_m", "track_kind", "track_cd", "baba_cd",
        "grade_tier", "field_size", "umaban", "ketto_num", "has_result", "result_ijyo_cd",
        "result_rank", "result_margin_sec", "result_weight_kg", "futan_kg", "kisyu_code",
        "weight_change_kg", "result_time_sec", "result_jyuni_4c", "result_last_3f_sec", "age",
        "target_top3"]
RESULT_COLS = ["result_ijyo_cd", "result_rank", "result_margin_sec", "result_weight_kg",
               "weight_change_kg", "result_time_sec", "result_jyuni_4c", "result_last_3f_sec",
               "target_top3"]
STD_FROM, STD_TO = "2004-01-01", "2008-12-31"
JYO = [f"{i:02d}" for i in range(1, 11)]

FEATS = ["valid", "log_days", "kyori_k", "dkyori", "turf", "same_track", "same_jyo",
         "same_jockey", "baba", "grade", "field", "futan", "dfutan", "weight", "wchange",
         "umaban_frac", "age", "rank_frac", "won", "top3", "dnf", "margin", "fig", "fig_win",
         "l3f_rank", "l3f_diff", "c4_frac", "fig_missing", "var", "fig_adj"] + [f"jyo_{j}" for j in JYO]
P_COLS = ["rank_frac", "won", "top3", "dnf", "margin", "fig", "fig_win", "l3f_rank",
          "l3f_diff", "c4_frac", "fig_missing", "var", "fig_adj"]
if NO_VAR:
    FEATS = [f for f in FEATS if f not in ("var", "fig_adj")]
    P_COLS = [c for c in P_COLS if c not in ("var", "fig_adj")]


def num(s):
    return pd.to_numeric(s, errors="coerce").astype(float)


def per_run(df: pd.DataFrame, std: pd.Series) -> pd.DataFrame:
    """1行 = 1出走の、その出走の結果から作る値（予想する行との相対の値は後で足す）。"""
    p = pd.DataFrame(index=df.index)
    fs = num(df["field_size"])
    rank = num(df["result_rank"])
    ijyo = df["result_ijyo_cd"].fillna("0").astype(str)
    ok = df["has_result"].astype(bool) & ijyo.isin(["0"]) & rank.gt(0)
    p["rank_frac"] = np.where(ok, (rank - 1) / (fs - 1).clip(lower=1), np.nan)
    p["won"] = np.where(ok, (rank == 1).astype(float), np.nan)
    p["top3"] = np.where(ok, (rank <= 3).astype(float), np.nan)
    p["dnf"] = (df["has_result"].astype(bool) & ~ijyo.isin(["0"])).astype(float)
    p["margin"] = np.where(ok, num(df["result_margin_sec"]).clip(0, 5), np.nan)
    t = num(df["result_time_sec"]).where(ok)
    km = num(df["kyori_m"]) / 1000
    key = df["jyo_cd"].astype(str) + "_" + df["track_cd"].astype(str) + "_" + df["kyori_m"].astype(str)
    st = key.map(std)
    p["fig"] = ((st - t / km)).clip(-3, 3)          # 秒/km、速いほど大きい
    win_t = t.groupby(df["race_id"]).transform("min")
    p["fig_win"] = ((st - win_t / km)).clip(-3, 3)
    l3 = num(df["result_last_3f_sec"]).where(ok & num(df["result_last_3f_sec"]).gt(0))
    p["l3f_rank"] = (l3.groupby(df["race_id"]).rank(method="average") - 1) / (fs - 1).clip(lower=1)
    p["l3f_diff"] = (l3 - l3.groupby(df["race_id"]).transform("min")).clip(0, 4)
    c4 = num(df["result_jyuni_4c"]).where(ok & num(df["result_jyuni_4c"]).gt(0))
    p["c4_frac"] = (c4 - 1) / (fs - 1).clip(lower=1)
    p["fig_missing"] = p["fig"].isna().astype(float)
    # その日の馬場の速さ（同じ日・競馬場・芝ダの全レースの勝ち馬の指数の平均。どれも過去のレース）
    day_key = df["race_date"].astype(str) + "_" + df["jyo_cd"].astype(str) + "_" + df["track_kind"].astype(str)
    first = ~df["race_id"].duplicated()
    var = p.loc[first, "fig_win"].groupby(day_key[first]).mean()
    p["var"] = day_key.map(var)
    p["fig_adj"] = (p["fig"] - p["var"]).clip(-3, 3)
    return p


def standards(df: pd.DataFrame) -> pd.Series:
    d = df[(df["race_date"] >= STD_FROM) & (df["race_date"] <= STD_TO) & df["has_result"]]
    ok = d["result_ijyo_cd"].fillna("0").astype(str).eq("0") & num(d["result_rank"]).le(3)
    d = d[ok]
    key = d["jyo_cd"].astype(str) + "_" + d["track_cd"].astype(str) + "_" + d["kyori_m"].astype(str)
    v = num(d["result_time_sec"]) / (num(d["kyori_m"]) / 1000)
    g = v.groupby(key)
    s = g.median()
    return s[g.size() >= 30]


def build(df: pd.DataFrame, std: pd.Series, target_mask: np.ndarray, return_src: bool = False):
    """df は日付・馬で並べ替え済みである必要はない。target_mask の行の系列 [n, K, D] を返す。"""
    pr = per_run(df, std)
    order = np.lexsort((df["race_date"].to_numpy(), df["ketto_num"].astype(str).to_numpy()))
    horse = df["ketto_num"].astype(str).to_numpy()[order]
    date = df["race_date"].to_numpy()[order]
    pos = np.empty(len(df), np.int64)
    pos[order] = np.arange(len(df))
    tgt = np.flatnonzero(target_mask)
    tp = pos[tgt]
    kyori = num(df["kyori_m"]).to_numpy()
    turf = (df["track_kind"].astype(str) == "turf").to_numpy().astype(float)
    jyo = df["jyo_cd"].astype(str).to_numpy()
    jockey = df["kisyu_code"].astype(str).to_numpy()
    futan = num(df["futan_kg"]).to_numpy()
    baba = num(df["baba_cd"]).to_numpy()
    grade = num(df["grade_tier"]).to_numpy()
    fs = num(df["field_size"]).to_numpy()
    wt = num(df["result_weight_kg"]).where(df["has_result"].astype(bool)).to_numpy()
    wch = num(df["weight_change_kg"]).where(df["has_result"].astype(bool)).to_numpy()
    has_res = df["has_result"].astype(bool).to_numpy()
    uma = num(df["umaban"]).to_numpy()
    age = num(df["age"]).to_numpy()
    pmat = pr[P_COLS].to_numpy()
    out = np.zeros((len(tgt), K, len(FEATS)), np.float32)
    src_out = -np.ones((len(tgt), K), np.int64)      # 過去走の元の行番号（df の位置）
    cur_date = df["race_date"].to_numpy()[tgt]
    for k in range(1, K + 1):
        q = tp - k
        okq = q >= 0
        qq = np.where(okq, q, 0)
        same = okq & (horse[qq] == horse[tp]) & (date[qq] < cur_date)
        src = order[qq]          # 元の行番号
        o = out[:, k - 1, :]
        sel = same
        s_ = src[sel]
        t_ = tgt[sel]
        # 過去走は結果のある出走であること（結果の無い行を valid=1・結果 0 として並べない）。今のデータ版では起きない
        if not has_res[s_].all():
            raise SystemExit(f"予想する日より前に結果の無い出走が {int((~has_res[s_]).sum())} 件ある（k={k}）。"
                             "過去走の選び方が想定していない入力なので止める")
        days = (cur_date[sel] - df["race_date"].to_numpy()[s_]).astype("timedelta64[D]").astype(float)
        vals = {
            "valid": np.ones(sel.sum()),
            "log_days": np.log1p(days),
            "kyori_k": kyori[s_] / 1000,
            "dkyori": (kyori[s_] - kyori[t_]) / 1000,
            "turf": turf[s_],
            "same_track": (turf[s_] == turf[t_]).astype(float),
            "same_jyo": (jyo[s_] == jyo[t_]).astype(float),
            "same_jockey": (jockey[s_] == jockey[t_]).astype(float),
            "baba": baba[s_],
            "grade": grade[s_],
            "field": fs[s_] / 18,
            "futan": futan[s_] - 55,
            "dfutan": futan[t_] - futan[s_],
            "weight": (wt[s_] - 470) / 30,
            "wchange": wch[s_] / 10,
            "umaban_frac": uma[s_] / fs[s_].clip(1),
            "age": age[s_],
        }
        for j, name in enumerate(P_COLS):
            vals[name] = pmat[s_, j]
        for jj in JYO:
            vals[f"jyo_{jj}"] = (jyo[s_] == jj).astype(float)
        block = np.zeros((sel.sum(), len(FEATS)), np.float32)
        for j, name in enumerate(FEATS):
            v = np.asarray(vals[name], dtype=np.float64)
            block[:, j] = np.nan_to_num(v, nan=0.0)
        o[sel] = block
        src_out[sel, k - 1] = s_
    if return_src:
        return out, src_out
    return out


def main():
    df = pd.read_parquet(DS, columns=COLS)
    df = df[df["race_date"] >= "2004-01-01"].copy()
    std = standards(df)
    print("standards", len(std), flush=True)
    target = (df["race_date"] >= "2009-01-01").to_numpy()
    if "--check" not in sys.argv:
        rows = pd.read_parquet(OUT / "rows.parquet", columns=["race_id", "umaban", "ketto_num", "race_date"])
        tab = df[df["race_date"] >= "2009-01-01"]
        # 特徴量表と同じ行の順であること（同じレース・同じ馬番・同じ馬）
        if len(tab) != len(rows):
            raise SystemExit(f"行数が特徴量表と違う: {len(tab)} / {len(rows)}")
        for c in ("race_id", "umaban", "ketto_num"):
            bad = int((tab[c].astype(str).to_numpy() != rows[c].astype(str).to_numpy()).sum())
            if bad:
                raise SystemExit(f"{c} が特徴量表と {bad} 行で違う（データセット {DS} と表 {OUT} の組み合わせを確かめる）")
    if "--check" in sys.argv:
        rng = np.random.default_rng(0)
        days = df.loc[(df["race_date"] >= "2015-01-01") & df["has_result"], "race_date"].unique()
        for D in rng.choice(days, 4, replace=False):
            D = pd.Timestamp(D)
            full = build(df, std, (df["race_date"] == D).to_numpy())
            cut = df[df["race_date"] <= D].copy()
            on = cut["race_date"] == D
            for c in RESULT_COLS:
                cut.loc[on, c] = np.nan
            cut.loc[on, "has_result"] = False
            trunc = build(cut, std, (cut["race_date"] == D).to_numpy())
            same = np.array_equal(full, trunc)
            print("truncation", D.date(), full.shape, "ok" if same else "FAIL", flush=True)
            assert same
        return
    seq, src = build(df, std, target, return_src=True)
    np.save(OUT / f"{NAME}.npy", seq.astype(np.float16))
    # 過去走の行を特徴量表の行番号にする（表は 2009年から。それより前の過去走は -1）
    tabpos = np.cumsum(target) - 1
    srcpos = np.where(src >= 0, np.where(target[np.maximum(src, 0)], tabpos[np.maximum(src, 0)], -1), -1)
    if K == 10:
        # 過去走の行番号は K=10 の版どうしで共通（seq.npy / seq2.npy）。無ければ作り、あれば一致を確かめる
        src_path = OUT / "seq_src.npy"
        if src_path.exists():
            assert np.array_equal(srcpos.astype(np.int32), np.load(src_path))
        else:
            np.save(src_path, srcpos.astype(np.int32))
    else:
        np.save(OUT / f"{NAME}_src.npy", srcpos.astype(np.int32))
    (OUT / f"{NAME}_meta.json").write_text(json.dumps({"K": K, "feats": FEATS, "std_years": [STD_FROM, STD_TO]}),
                                       encoding="utf-8")
    print("seq", seq.shape, "valid share k1", seq[:, 0, 0].mean(), flush=True)


if __name__ == "__main__":
    main()
