"""単勝の 2段目のモデル: 馬ごとの「100円あたりの単勝払戻 ÷ 100」を、発走前に分かる値だけで予測し、予測が高い馬を買う。

入力（当日のオッズ・人気は使わない）:
  NN の出力 pw・qn・z・順位 rk・1位との差 gap・レースの eh_n・頭数
  過去走の市場の評価（その馬の前走までの確定人気・確定単勝オッズ。発走前に分かる）と着順・間隔・騎手
  NN の特徴量の一部（距離・年齢・格・斤量・馬体重・近走）
目的: win_pay / 100（Tweedie 損失）

期間: 開発 2021-09-01〜2026-11-01（NN の表 data/ml/explore/nn の範囲）。盲検 A 2019-01-01〜2021-08-31 は build で別ファイルに分け、
cv・fit では読まない。

  python scripts/ml/nn/roi_value.py build        # 特徴量の表（開発 / 盲検）を作る
  python scripts/ml/nn/roi_value.py cv           # 開発期間の中で年を1つずつ抜いて予測し、閾値ごとの回収率を出す
  python scripts/ml/nn/roi_value.py fit          # 開発期間全体で学習してモデルを保存（規則の固定の前に）
  python scripts/ml/nn/roi_value.py blind        # 固定した規則（roi_value_rule.json）を盲検 A に1回だけ当てる
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roi_lib as R  # noqa: E402
import roi_win as W  # noqa: E402

OUT = R.MAIN / "value"
DEV = ("2021-09-01", "2026-11-01")
BLIND = ("2019-01-01", "2021-08-31")
FEAT_COLS = ["kyori_m", "age", "grade_tier", "month", "c_futan", "c_futan_rel", "c_weight", "c_zogen", "c_umaban",
             "x_rank_last1", "x_rank_mean3", "x_top3_rate5", "x_is_firstup", "x_jockey_upgrade", "x_runs_365",
             "x_fig_ewm", "x_rel_x_fig_ewm_pct"]
CAT_COLS = ["track_kind", "jyo_cd", "sex_cd", "kisyu_code"]
NN_COLS = ["pw", "qn", "z", "rk", "gap", "eh_n", "fs", "pw_share2"]
HIST_COLS = ["h_n", "h_ninki1", "h_ninki_rel1", "h_lodds1", "h_lodds_mean3", "h_rank1", "h_days", "h_beat_mkt3"]
LOG = R.MAIN / "roi_value_runs.jsonl"
RULE = R.MAIN / "roi_value_rule.json"


def history() -> pd.DataFrame:
    """SE（中央10場）から、各出走の「その前までの」市場の評価と結果。"""
    out = []
    for v in W.SE_VERSIONS:
        d = pd.read_csv(W.V40 / v / "race_horses.csv", dtype=str,
                        usecols=["race_id", "umaban", "ketto_num", "kisyu_code", "result_kakutei_jyuni", "result_odds", "result_ninki"])
        d = d[(d["race_id"].str[:4].astype(int) >= 2014) & d["race_id"].str[8:10].isin([f"{i:02d}" for i in range(1, 11)])]
        out.append(d)
    d = pd.concat(out, ignore_index=True).drop_duplicates(["race_id", "umaban"], keep="last")
    d["date"] = pd.to_datetime(d["race_id"].str[:8])
    d["odds"] = pd.to_numeric(d["result_odds"], errors="coerce")
    d["ninki"] = pd.to_numeric(d["result_ninki"], errors="coerce")
    d["pos"] = pd.to_numeric(d["result_kakutei_jyuni"], errors="coerce")
    d["fsz"] = d.groupby("race_id")["umaban"].transform("size")
    d = d.sort_values(["ketto_num", "date", "race_id"]).reset_index(drop=True)
    g = d.groupby("ketto_num")
    lo = np.log(d["odds"].where(d["odds"] > 0))
    d["h_n"] = g.cumcount()
    d["h_ninki1"] = g["ninki"].shift(1)
    d["h_ninki_rel1"] = (d["ninki"] / d["fsz"]).groupby(d["ketto_num"]).shift(1)
    d["h_lodds1"] = lo.groupby(d["ketto_num"]).shift(1)
    d["h_lodds_mean3"] = lo.groupby(d["ketto_num"]).transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    d["h_rank1"] = g["pos"].shift(1)
    d["h_days"] = (d["date"] - g["date"].shift(1)).dt.days
    # 前3走で「人気より上の着順」だった度合い（人気 − 着順 の平均）
    d["h_beat_mkt3"] = (d["ninki"] - d["pos"]).groupby(d["ketto_num"]).transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    return d[["race_id", "umaban", "kisyu_code"] + HIST_COLS]


def build():
    OUT.mkdir(exist_ok=True)
    h = R.horse_table()
    h = h[(h["date"] >= BLIND[0]) & (h["date"] <= DEV[1]) & (h["src"] != "2026fwd")].copy()
    z2 = h[h["rk"] == 2].set_index("race_id")["z"]
    h["gap"] = h["z"] - h["race_id"].map(z2)
    pw_sorted = h.groupby("race_id")["pw"].transform(lambda s: s.nlargest(2).sum())
    h["pw_share2"] = h["pw"] / pw_sorted
    # NN の表の行番号で特徴量を引く
    rows = pd.read_parquet(R.MAIN / "rows.parquet", columns=["race_id", "umaban"])
    rows["row"] = np.arange(len(rows))
    h = h.merge(rows, on=["race_id", "umaban"], how="left")
    assert h["row"].notna().all()
    f = pd.read_parquet(R.MAIN / "features.parquet", columns=FEAT_COLS + ["track_kind", "jyo_cd", "sex_cd"])
    h = pd.concat([h.reset_index(drop=True), f.iloc[h["row"].to_numpy()].reset_index(drop=True)], axis=1)
    del f
    hist = history()
    h = h.merge(hist, on=["race_id", "umaban"], how="left")
    se = W.se_win(2019)
    h = h.merge(se[["race_id", "umaban", "win_pay", "dead_heat_win"]], on=["race_id", "umaban"], how="left")
    miss = h["win_pay"].isna()
    print(f"払戻（SE）の無い馬 {miss.sum()} 頭（{h.loc[miss, 'race_id'].nunique()}R）→ 除く")
    h = h[~miss]
    for c in CAT_COLS:
        h[c] = h[c].astype(str)
    dev = h[(h["date"] >= DEV[0]) & (h["date"] <= DEV[1])]
    blind = h[(h["date"] >= BLIND[0]) & (h["date"] <= BLIND[1])]
    dev.to_parquet(OUT / "dev.parquet")
    blind.drop(columns=["win_pay", "dead_heat_win", "t3", "rank"]).to_parquet(OUT / "blind_x.parquet")
    blind[["race_id", "umaban", "win_pay", "dead_heat_win"]].to_parquet(OUT / "blind_y.parquet")
    print(f"開発 {dev['race_id'].nunique()}R {len(dev)} 頭 / 盲検 A {blind['race_id'].nunique()}R {len(blind)} 頭（結果は blind_y に分けた）")


def xcols():
    return NN_COLS + HIST_COLS + FEAT_COLS + CAT_COLS


def train(df: pd.DataFrame, seed: int = 0, iters: int = 600):
    from catboost import CatBoostRegressor
    m = CatBoostRegressor(loss_function="Tweedie:variance_power=1.5", iterations=iters, learning_rate=0.05, depth=6,
                          l2_leaf_reg=10, random_seed=seed, verbose=0, thread_count=4, cat_features=CAT_COLS)
    m.fit(df[xcols()], df["win_pay"] / 100.0)
    return m


def fold_of(d: pd.Series) -> pd.Series:
    y = d.dt.year
    return y.where(y > 2021, 2022)     # 2021-09〜12 は 2022 の組に入れる


def cv():
    dev = pd.read_parquet(OUT / "dev.parquet")
    dev["fold"] = fold_of(dev["date"])
    preds = []
    for f in sorted(dev["fold"].unique()):
        tr, te = dev[dev["fold"] != f], dev[dev["fold"] == f]
        m = train(tr)
        preds.append(pd.Series(m.predict(te[xcols()]), index=te.index))
        print(f"  組 {f}: 学習 {tr['race_id'].nunique()}R → 予測 {te['race_id'].nunique()}R", flush=True)
    dev["pred"] = pd.concat(preds)
    dev[["race_id", "umaban", "date", "fold", "pred", "win_pay", "pw", "rk"]].to_parquet(OUT / "dev_oof.parquet")
    report(dev)


def report(dev: pd.DataFrame):
    dev = dev.assign(cost=100.0)
    print("== 予測の 1点あたりの払戻 ÷ 100 の閾値ごと（開発・年を抜いた予測）")
    for t in [0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.8, 2.0]:
        s = dev[dev["pred"] >= t]
        if len(s) < 30:
            continue
        d = R.roi_ci(s["cost"].to_numpy(), s["win_pay"].to_numpy(float), s["date"].to_numpy(), n_boot=1000)
        yr = s.groupby("fold").apply(lambda x: x["win_pay"].sum() / (100 * len(x)), include_groups=False).round(2).to_dict()
        print(f"  pred≥{t:.1f}: " + R.fmt(d) + f" 年別 {yr}")
    print("== 予測の分位ごと")
    dev["q"] = pd.qcut(dev["pred"].rank(method="first"), 20, labels=False)
    g = dev.groupby("q").agg(n=("pred", "size"), pred=("pred", "mean"), roi=("win_pay", lambda x: x.sum() / (100 * len(x))))
    print(g.round(3).tail(8).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"build": build, "cv": cv}[cmd]()
