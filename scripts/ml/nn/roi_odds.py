"""締切前の単勝オッズ（時系列オッズ、発走 M 分前までの最後の時点）と NN を条件付きロジットで合成し、期待値の高い馬の単勝を買う。

市場の確率 q = (1/オッズ) をレース内で合計 1 にそろえたもの（M 分前の時点）。
合成 p ∝ exp(a·log q + b·z + c·drift)。z は NN の種平均の標準化スコア、drift = log(オッズ60分前 / オッズM分前)（買われている度合い）。
期待値 EV = p × オッズ(M分前)。回収率は確定の払戻（SE の確定単勝オッズ × 100、1着同着は × 0.5。HR と全件一致を確認済み）で計算する。

期間: 開発 2021-09-01〜2026-12-06 ／ 盲検 A 2019-01-01〜2021-08-31（build で払戻を別ファイルに分け、cv では読まない）。
M 分前までにオッズの無い馬（予測表にあってオッズが無い）はそのレースを買わない。オッズがあって予測表に無い馬がいるレースは数えて報告する。

  python scripts/ml/nn/roi_odds.py build
  python scripts/ml/nn/roi_odds.py cv [--M 10]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roi_lib as R  # noqa: E402
import roi_win as W  # noqa: E402

OUT = R.MAIN / "odds"
PRE = R.ROOT / "data/odds_ts/pre.parquet"
DEV = ("2021-09-01", "2026-12-06")
BLIND = ("2019-01-01", "2021-08-31")


def build():
    OUT.mkdir(exist_ok=True)
    h = R.horse_table()
    h = h[(h["date"] >= BLIND[0]) & (h["date"] <= DEV[1])].copy()
    pre = pd.read_parquet(PRE, columns=["race_id", "umaban", "M", "tan", "fuku_lo", "fuku_hi"])
    pre = pre[pre["M"] > 0]
    wide = pre.pivot_table(index=["race_id", "umaban"], columns="M", values=["tan", "fuku_lo", "fuku_hi"])
    wide.columns = [f"{a}{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    # オッズがあって予測表に無い馬（取消・除外の後に残った差など）がいるレース
    extra = wide.merge(h[["race_id", "umaban"]], on=["race_id", "umaban"], how="left", indicator=True)
    extra_r = set(extra.loc[extra["_merge"] == "left_only", "race_id"])
    h = h.merge(wide, on=["race_id", "umaban"], how="left")
    h["odds_extra_race"] = h["race_id"].isin(extra_r)
    se = W.se_win(2019)
    h = h.merge(se[["race_id", "umaban", "win_pay"]], on=["race_id", "umaban"], how="left")
    assert h["win_pay"].notna().all(), h["win_pay"].isna().sum()
    dev = h[(h["date"] >= DEV[0]) & (h["date"] <= DEV[1])]
    blind = h[(h["date"] >= BLIND[0]) & (h["date"] <= BLIND[1])]
    dev.to_parquet(OUT / "dev.parquet")
    blind.drop(columns=["win_pay", "t3", "rank"]).to_parquet(OUT / "blind_x.parquet")
    blind[["race_id", "umaban", "win_pay"]].to_parquet(OUT / "blind_y.parquet")
    for name, d in [("開発", dev), ("盲検 A", blind)]:
        nr = d["race_id"].nunique()
        no10 = d.groupby("race_id")["tan10"].apply(lambda s: s.isna().any()).sum()
        print(f"{name} {nr}R {len(d)}頭  M=10 のオッズが欠けた馬のいるレース {no10}R  オッズがあって予測表に無い馬のいるレース "
              f"{d.loc[d['odds_extra_race'], 'race_id'].nunique()}R")


def prep(d: pd.DataFrame, M: int) -> pd.DataFrame:
    tan = d[f"tan{M}"]
    ok = tan.notna().groupby(d["race_id"]).transform("all")
    d = d[ok & (d["fs"] >= 2)].copy()
    inv = 1 / d[f"tan{M}"]
    d["lq"] = np.log(inv / inv.groupby(d["race_id"]).transform("sum"))
    d["drift"] = np.log(d["tan60"] / d[f"tan{M}"]).fillna(0)
    d["drift_a"] = np.log(d["tan60"] / d["tan30"]).fillna(0)
    d["drift_b"] = np.log(d["tan30"] / d[f"tan{M}"]).fillna(0)
    d["drift_c"] = np.log(d["tan10"] / d[f"tan{M}"]).fillna(0) if M < 10 else 0.0   # 直前の動き（10分前→M分前）
    d["drift_b2"] = np.log(d["tan30"] / d["tan10"]).fillna(0)
    d["lq2"] = d["lq"] ** 2
    d["lqfs"] = d["lq"] * np.log(d["fs"])
    d["lqn"] = np.log(d["qn"].clip(1e-4, 2.99) / (3 - d["qn"].clip(1e-4, 2.99)))
    d["zfs"] = d["z"] * np.log(d["fs"])
    fm = np.sqrt(d[f"fuku_lo{M}"] * d[f"fuku_hi{M}"])
    finv = (1 / fm).fillna(0)
    d["lf"] = np.log((finv / finv.groupby(d["race_id"]).transform("sum")).clip(1e-4))   # 複勝の市場の確率（相対）
    d["lf_lq"] = d["lf"] - d["lq"]                                                      # 複勝で単勝より買われている度合い
    d["drift_f"] = np.log(np.sqrt(d["fuku_lo60"] * d["fuku_hi60"]) / fm).fillna(0)
    d["odds"] = d[f"tan{M}"]
    d["win"] = (d["win_pay"] > 0).astype(float)
    return d


def fit_clogit(d: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, float]:
    """レース内 softmax の最尤推定。返り値（係数, 1レースあたりの対数尤度）。"""
    X = d[cols].to_numpy()
    y = d["win"].to_numpy()
    g = pd.factorize(d["race_id"])[0]
    G = g.max() + 1
    has = np.bincount(g, y, G) > 0

    def nll(w):
        u = X @ w
        mx = np.full(G, -np.inf)
        np.maximum.at(mx, g, u)
        e = np.exp(u - mx[g])
        lse = np.log(np.bincount(g, e, G)) + mx
        ll = np.bincount(g, u * y, G) - lse
        p = e / np.bincount(g, e, G)[g]
        grad = X.T @ (y - p * has[g])
        return -ll[has].sum(), -grad

    w0 = np.zeros(len(cols))
    w0[0] = 1.0
    r = minimize(nll, w0, jac=True, method="L-BFGS-B")
    return r.x, -r.fun / has.sum()


def predict(d: pd.DataFrame, cols, w) -> np.ndarray:
    u = d[cols].to_numpy() @ w
    u = pd.Series(u, index=d.index)
    e = np.exp(u - u.groupby(d["race_id"]).transform("max"))
    return (e / e.groupby(d["race_id"]).transform("sum")).to_numpy()


def ll_of(d, p):
    m = d["win"] > 0
    return np.log(p[m.to_numpy()]).sum() / d.loc[m, "race_id"].nunique()


def fold_of(s):
    y = s.dt.year
    return y.where(y > 2021, 2022)


def cv(M: int):
    dev = prep(pd.read_parquet(OUT / "dev.parquet"), M)
    dev["fold"] = fold_of(dev["date"])
    specs = {"市場だけ": ["lq"], "市場+NN": ["lq", "z"], "市場+NN+動き": ["lq", "z", "drift"]}
    oof = {k: pd.Series(np.nan, index=dev.index) for k in specs}
    print(f"== M={M} 開発 {dev['race_id'].nunique()}R（年を1つずつ抜いて係数を推定し、抜いた年を予測）")
    for f in sorted(dev["fold"].unique()):
        tr, te = dev[dev["fold"] != f], dev[dev["fold"] == f]
        line = []
        for k, cols in specs.items():
            w, _ = fit_clogit(tr, cols)
            p = predict(te, cols, w)
            oof[k].loc[te.index] = p
            line.append(f"{k} {np.round(w, 3).tolist()} LL {ll_of(te, p):.4f}")
        print(f"  {f}: " + " / ".join(line), flush=True)
    for k in specs:
        print(f"  全体 {k}: LL/レース {ll_of(dev, oof[k].to_numpy()):.4f}")
    dev["p"] = oof["市場+NN+動き"]
    dev["p2"] = oof["市場+NN"]
    dev.to_parquet(OUT / f"dev_oof_M{M}.parquet")
    for pc in ["p2", "p"]:
        dev["ev"] = dev[pc] * dev["odds"]
        print(f"== 期待値の帯ごとの回収率（{pc}、確定の払戻）")
        for cap in [10, 20, 50, 1000]:
            for t in [1.0, 1.05, 1.1, 1.2, 1.3]:
                s = dev[(dev["ev"] >= t) & (dev["odds"] <= cap)]
                if len(s) < 50:
                    continue
                d = R.roi_ci(np.full(len(s), 100.0), s["win_pay"].to_numpy(float), s["date"].to_numpy(), n_boot=1000)
                yr = s.groupby("fold").apply(lambda x: x["win_pay"].sum() / (100 * len(x)), include_groups=False).round(2).to_dict()
                print(f"  オッズ≤{cap:4d} EV≥{t:.2f}: " + R.fmt(d) + f" 年別 {yr}")


MODELS = {"市場だけ": ["lq"], "市場+NN": ["lq", "z"], "市場+NN+動き": ["lq", "z", "drift"],
          "+動き2区間": ["lq", "z", "drift_a", "drift_b"],
          "+偏り": ["lq", "lq2", "z", "drift_a", "drift_b"],
          "+偏り+頭数": ["lq", "lq2", "lqfs", "z", "zfs", "drift_a", "drift_b"],
          "+3着頭": ["lq", "lq2", "lqfs", "z", "zfs", "lqn", "drift_a", "drift_b"],
          "+直前": ["lq", "lq2", "lqfs", "z", "zfs", "lqn", "drift_a", "drift_b2", "drift_c"],
          "+複勝": ["lq", "lq2", "lqfs", "z", "zfs", "lqn", "drift_a", "drift_b", "lf_lq"],
          "+複勝動き": ["lq", "lq2", "lqfs", "z", "zfs", "lqn", "drift_a", "drift_b", "lf_lq", "drift_f"]}


def models(M: int):
    """回収率を見ずに、年を抜いた対数尤度だけで確率のモデルを比べる。"""
    dev = prep(pd.read_parquet(OUT / "dev.parquet"), M)
    dev["fold"] = fold_of(dev["date"])
    for k, cols in MODELS.items():
        p = pd.Series(np.nan, index=dev.index)
        per = []
        for f in sorted(dev["fold"].unique()):
            tr, te = dev[dev["fold"] != f], dev[dev["fold"] == f]
            w, _ = fit_clogit(tr, cols)
            p.loc[te.index] = predict(te, cols, w)
            per.append(round(ll_of(te, p.loc[te.index].to_numpy()), 4))
        print(f"  {k:12s} LL/レース {ll_of(dev, p.to_numpy()):.4f} 年別 {per}  係数（全体）{np.round(fit_clogit(dev, cols)[0], 3).tolist()}", flush=True)


def bands(M: int, model: str):
    dev = prep(pd.read_parquet(OUT / "dev.parquet"), M)
    dev["fold"] = fold_of(dev["date"])
    cols = MODELS[model]
    p = pd.Series(np.nan, index=dev.index)
    for f in sorted(dev["fold"].unique()):
        tr, te = dev[dev["fold"] != f], dev[dev["fold"] == f]
        w, _ = fit_clogit(tr, cols)
        p.loc[te.index] = predict(te, cols, w)
    dev["p"] = p
    dev["ev"] = dev["p"] * dev["odds"]
    dev["fin"] = dev["win_pay"] / 100
    dev.to_parquet(OUT / f"dev_oof_M{M}_{model}.parquet")
    print(f"== {model} M={M}: 期待値の帯ごと（見込み EV の平均 と 確定の払戻での回収率）")
    dev["b"] = pd.cut(dev["ev"], [0, .6, .8, .9, 1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 99])
    for cap in [10, 30, 1000]:
        x = dev[dev["odds"] <= cap]
        g = x.groupby("b", observed=True).agg(n=("ev", "size"), ev=("ev", "mean"), roi=("fin", "mean"))
        print(f"  オッズ≤{cap}\n" + g.round(3).to_string())
    for cap in [10, 20, 30, 50, 1000]:
        for t in [1.0, 1.05, 1.1, 1.15, 1.2]:
            s = dev[(dev["ev"] >= t) & (dev["odds"] <= cap)]
            d = R.roi_ci(np.full(len(s), 100.0), s["win_pay"].to_numpy(float), s["date"].to_numpy(), n_boot=1000)
            yr = s.groupby("fold").apply(lambda x: x["fin"].mean(), include_groups=False).round(2).to_dict()
            print(f"  オッズ≤{cap:4d} EV≥{t:.2f}: " + R.fmt(d) + f" 年別 {yr}")


CB_EXTRA = None   # roi_value の特徴量（過去走の市場の評価・騎手など）


def cb_frame(M: int, split: str = "dev") -> pd.DataFrame:
    import roi_value as V
    src = OUT / ("dev.parquet" if split == "dev" else "blind_x.parquet")
    d = pd.read_parquet(src)
    if split != "dev":
        d["win_pay"] = 0.0
    d = prep(d, M)
    vf = pd.read_parquet(V.OUT / ("dev.parquet" if split == "dev" else "blind_x.parquet"),
                         columns=["race_id", "umaban"] + V.HIST_COLS + V.FEAT_COLS + V.CAT_COLS)
    d = d.merge(vf, on=["race_id", "umaban"], how="inner")
    return d


def cb_cols():
    import roi_value as V
    return ["lq", "z", "lqn", "drift_a", "drift_b", "fs", "eh_n"] + V.HIST_COLS + V.FEAT_COLS + V.CAT_COLS


def cb_train(tr: pd.DataFrame, seed: int = 0):
    from catboost import CatBoostClassifier
    import roi_value as V
    m = CatBoostClassifier(iterations=800, learning_rate=0.05, depth=6, l2_leaf_reg=10, random_seed=seed, verbose=0,
                           thread_count=4, cat_features=V.CAT_COLS)
    m.fit(tr[cb_cols()], tr["win"])
    return m


def cb_softmax(d: pd.DataFrame, logit: np.ndarray, temp: float = 1.0) -> np.ndarray:
    u = pd.Series(logit * temp, index=d.index)
    e = np.exp(u - u.groupby(d["race_id"]).transform("max"))
    return (e / e.groupby(d["race_id"]).transform("sum")).to_numpy()


def cbcv(M: int):
    """CatBoost（市場・NN・過去走・騎手）と条件付きロジット（+3着頭）を、同じ行で年を抜いた対数尤度で比べる。"""
    dev = cb_frame(M)
    dev["fold"] = fold_of(dev["date"])
    cols = MODELS["+3着頭"]
    pc, pb = pd.Series(np.nan, index=dev.index), pd.Series(np.nan, index=dev.index)
    for f in sorted(dev["fold"].unique()):
        tr, te = dev[dev["fold"] != f], dev[dev["fold"] == f]
        w, _ = fit_clogit(tr, cols)
        pc.loc[te.index] = predict(te, cols, w)
        m = cb_train(tr)
        lt = m.predict(tr[cb_cols()], prediction_type="RawFormulaVal")
        # 学習の年での温度（レース内 softmax の 1 係数）
        tt = tr.assign(cbl=lt)
        temp, _ = fit_clogit(tt, ["cbl"])
        pb.loc[te.index] = cb_softmax(te, m.predict(te[cb_cols()], prediction_type="RawFormulaVal"), temp[0])
        print(f"  {f}: clogit LL {ll_of(te, pc.loc[te.index].to_numpy()):.4f} / CatBoost LL {ll_of(te, pb.loc[te.index].to_numpy()):.4f} 温度 {temp[0]:.3f}", flush=True)
    print(f"全体 {dev['race_id'].nunique()}R: clogit {ll_of(dev, pc.to_numpy()):.4f} / CatBoost {ll_of(dev, pb.to_numpy()):.4f}")
    dev["p_cl"], dev["p_cb"] = pc, pb
    dev[["race_id", "umaban", "date", "fold", "odds", "win_pay", "p_cl", "p_cb"]].to_parquet(OUT / f"cb_oof_M{M}.parquet")
    dev["fin"] = dev["win_pay"] / 100
    for name in ["p_cl", "p_cb"]:
        dev["ev"] = dev[name] * dev["odds"]
        print(f"== {name}")
        for t in [1.0, 1.05, 1.1, 1.15, 1.2, 1.3]:
            s = dev[dev["ev"] >= t]
            d = R.roi_ci(np.full(len(s), 100.0), s["win_pay"].to_numpy(float), s["date"].to_numpy(), n_boot=1000)
            yr = s.groupby("fold").apply(lambda x: x["fin"].mean(), include_groups=False).round(2).to_dict()
            print(f"  EV≥{t:.2f}: " + R.fmt(d) + f" 年別 {yr}")


def harville_top3(p: np.ndarray) -> np.ndarray:
    """勝率 p（合計 1）から Harville で P(3着以内)。"""
    n = len(p)
    p = np.clip(p, 1e-9, 1)
    out = p.copy()
    q2 = p[:, None] * p[None, :] / (1 - p[:, None])            # [j, i] j が1着、i が2着
    np.fill_diagonal(q2, 0)
    out += q2.sum(0)
    for j in range(n):
        for k in range(n):
            if j == k:
                continue
            pjk = p[j] * p[k] / (1 - p[j])
            rest = 1 - p[j] - p[k]
            if rest <= 1e-9:
                continue
            add = pjk * p / rest
            add[[j, k]] = 0
            out += add
    return np.clip(out, 0, 1)


def place(M: int):
    """複勝: 勝率（clogit, 年を抜く）→ Harville → 3着以内の較正（ロジスティック、年を抜く）→ EV = P3 × 複勝オッズの下限（M 分前）。
    回収率は実払戻（HR、返還は購入額 0）。"""
    from sklearn.linear_model import LogisticRegression
    dev = prep(pd.read_parquet(OUT / "dev.parquet"), M)
    dev["fold"] = fold_of(dev["date"])
    cols = MODELS["+3着頭"]
    p = pd.Series(np.nan, index=dev.index)
    for f in sorted(dev["fold"].unique()):
        tr, te = dev[dev["fold"] != f], dev[dev["fold"] == f]
        w, _ = fit_clogit(tr, cols)
        p.loc[te.index] = predict(te, cols, w)
    dev["p"] = p
    dev["h3"] = np.nan
    for rid, idx in dev.groupby("race_id").indices.items():
        dev.iloc[idx, dev.columns.get_loc("h3")] = harville_top3(dev["p"].to_numpy()[idx])
    dev["lh3"] = np.log(dev["h3"].clip(1e-4, 1 - 1e-4) / (1 - dev["h3"].clip(1e-4, 1 - 1e-4)))
    dev["t3w"] = (dev["rank"] <= 3).astype(float)
    pc = ["lh3", "lqn", "lf", "lq"]
    dev["p3"] = np.nan
    for f in sorted(dev["fold"].unique()):
        tr, te = dev[dev["fold"] != f], dev[dev["fold"] == f]
        lr = LogisticRegression(C=10, max_iter=1000).fit(tr[pc], tr["t3w"])
        dev.loc[te.index, "p3"] = lr.predict_proba(te[pc])[:, 1]
    pay = R.Payouts()
    dev = dev[dev["race_id"].isin(pay.races) & (dev["fs"] >= 5)].copy()
    cv_ = np.array([pay.ticket(r, "複勝", (u,)) for r, u in zip(dev["race_id"], dev["umaban"])])
    dev["cost"], dev["ret"] = cv_[:, 0], cv_[:, 1]
    dev["flo"] = dev[f"fuku_lo{M}"]
    dev["ev"] = dev["p3"] * dev["flo"]
    dev[["race_id", "umaban", "date", "fold", "p", "p3", "flo", f"fuku_hi{M}", "ev", "cost", "ret"]].to_parquet(OUT / f"place_oof_M{M}.parquet")
    print(f"== 複勝 M={M} 開発 {dev['race_id'].nunique()}R（年を抜いた予測、実払戻）")
    dev["b"] = pd.cut(dev["ev"], [0, .7, .8, .9, .95, 1.0, 1.05, 1.1, 1.2, 1.4, 99])
    g = dev[dev["cost"] > 0].groupby("b", observed=True).agg(n=("ev", "size"), ev=("ev", "mean"), roi=("ret", lambda x: x.sum() / (100 * len(x))))
    print(g.round(3).to_string())
    for cap in [3, 5, 10, 1000]:
        for t in [0.95, 1.0, 1.05, 1.1, 1.2]:
            s = dev[(dev["ev"] >= t) & (dev["flo"] <= cap)]
            if len(s) < 50:
                continue
            d = R.roi_ci(s["cost"].to_numpy(float), s["ret"].to_numpy(float), s["date"].to_numpy(), n_boot=1000)
            yr = s.groupby("fold").apply(lambda x: x["ret"].sum() / max(x["cost"].sum(), 1), include_groups=False).round(3).to_dict()
            print(f"  複勝下限≤{cap:4d} EV≥{t:.2f}: " + R.fmt(d) + f" 年別 {yr}")


RULE = R.MAIN / "roi_odds_rule.json"
LOG = R.MAIN / "roi_odds_runs.jsonl"


def blind_picks(rule: dict, dev_raw: pd.DataFrame | None = None, bx: pd.DataFrame | None = None):
    """固定した規則で盲検の買い目を出す（結果は読まない）。係数は開発期間全体で推定する。
    返り値 (買い目, 係数, 情報)。selftest では dev_raw / bx に開発期間の一部を渡す。"""
    M, cols = rule["M"], rule["features"]
    dev = prep(pd.read_parquet(OUT / "dev.parquet") if dev_raw is None else dev_raw, M)
    w, _ = fit_clogit(dev, cols)
    if bx is None:
        bx = pd.read_parquet(OUT / "blind_x.parquet")
    bx = bx.copy()
    bx["win_pay"] = 0.0
    info = {"races_all": int(bx["race_id"].nunique()),
            "races_extra_odds": int(bx.loc[bx["odds_extra_race"], "race_id"].nunique())}
    bx = prep(bx, M)
    info["races_used"] = int(bx["race_id"].nunique())
    bx["p"] = predict(bx, cols, w)
    bx["ev"] = bx["p"] * bx["odds"]
    s = bx[bx["ev"] >= rule["ev_min"]]
    if rule.get("odds_max"):
        s = s[s["odds"] <= rule["odds_max"]]
    return s.drop(columns=["win_pay"]), w.tolist(), info


def score(s: pd.DataFrame, y: pd.DataFrame, n_boot: int = 10000) -> dict:
    """買い目 s に結果 y を付けて回収率。主は「オッズがあって予測表に無い馬のいるレース」を除いた値、併記は含めた値。"""
    s = s.merge(y[["race_id", "umaban", "win_pay"]], on=["race_id", "umaban"], how="left")
    assert s["win_pay"].notna().all()
    out = {}
    for lab, m in [("main", ~s["odds_extra_race"].to_numpy()), ("with_extra", np.ones(len(s), bool))]:
        x = s[m]
        out[lab] = R.roi_ci(np.full(len(x), 100.0), x["win_pay"].to_numpy(float), x["date"].to_numpy(), n_boot=n_boot, seed=0)
    x = s[~s["odds_extra_race"].to_numpy()]
    out["by_year"] = {int(yv): R.roi_ci(np.full(int((x["date"].dt.year == yv).sum()), 100.0),
                                        x.loc[x["date"].dt.year == yv, "win_pay"].to_numpy(float),
                                        x.loc[x["date"].dt.year == yv, "date"].to_numpy(), n_boot=n_boot)
                      for yv in sorted(x["date"].dt.year.unique())}
    return out


def selftest(year: int):
    """開発期間の1年を盲検に見立てて blind_picks → score の経路を通し、bands と同じ計算の値と比べる。"""
    import json
    rule = json.loads(RULE.read_text(encoding="utf-8"))
    dev = pd.read_parquet(OUT / "dev.parquet")
    fy = fold_of(dev["date"])
    s, w, info = blind_picks(rule, dev[fy != year], dev[fy == year].drop(columns=["win_pay"]))
    r = score(s, dev[fy == year])
    print(f"selftest {year}: 係数 {np.round(w, 3).tolist()} {info} 主 " + R.fmt(r["main"]) + " / 含めた " + R.fmt(r["with_extra"]))
    # 同じ年を bands と同じ計算（prep → fit → predict）で
    d = prep(dev, rule["M"])
    d["fold"] = fold_of(d["date"])
    tr, te = d[d["fold"] != year], d[d["fold"] == year].copy()
    w2, _ = fit_clogit(tr, rule["features"])
    te["ev"] = predict(te, rule["features"], w2) * te["odds"]
    x = te[te["ev"] >= rule["ev_min"]]
    print(f"  bands と同じ計算（含めた）: {len(x)}点 回収率 {x['win_pay'].sum() / (100 * len(x)):.4f}")


def blind(count_only: bool):
    import hashlib
    import json
    from datetime import datetime, timezone
    raw = RULE.read_bytes()
    rule = json.loads(raw)
    s, w, info = blind_picks(rule)
    nm = int((~s["odds_extra_race"]).sum())
    print(f"係数 {np.round(w, 4).tolist()}  盲検 A {info}  買う点数 {len(s)}（主 {nm}）オッズの中央値 {s['odds'].median():.1f}")
    if count_only:
        return
    prev = [json.loads(x) for x in LOG.read_text(encoding="utf-8").splitlines()] if LOG.exists() else []
    # 盲検 A は一度だけ。名前・規則のハッシュ・盲検の期間のどれかが過去の実行と同じなら、理由の文を付けたときだけ再実行（理由は記録に残す）
    digest = hashlib.sha256(raw).hexdigest()
    i = sys.argv.index("--rerun-reason") if "--rerun-reason" in sys.argv else -1
    reason = sys.argv[i + 1] if 0 <= i < len(sys.argv) - 1 else None
    used = any(p["rule"] == rule["name"] or p.get("rule_sha256") == digest or p.get("blind_period", rule["blind_period"]) == rule["blind_period"]
               for p in prev)
    if used and not (reason and reason.strip() and not reason.startswith("--")):
        raise SystemExit("盲検 A は当て済み。再実行は --rerun-reason \"理由\" を付ける")
    inputs = {n: hashlib.sha256((OUT / n).read_bytes()).hexdigest()[:16] for n in ["dev.parquet", "blind_x.parquet", "blind_y.parquet"]}
    inputs["pre.parquet"] = hashlib.sha256(PRE.read_bytes()).hexdigest()[:16]
    r = score(s, pd.read_parquet(OUT / "blind_y.parquet"))
    clean = lambda d: {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}  # noqa: E731
    out = {"at": datetime.now(timezone.utc).isoformat(), "rule": rule["name"], "rule_sha256": digest, "rerun_reason": reason,
           "blind_period": rule["blind_period"], "inputs_sha256_16": inputs,
           "coef": w, "info": info, "main": clean(r["main"]), "with_extra": clean(r["with_extra"]),
           "by_year": {k: clean(v) for k, v in r["by_year"].items()}}
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print("盲検 A（主）: " + R.fmt(r["main"]))
    print("盲検 A（取消の織り込みを含めた）: " + R.fmt(r["with_extra"]))
    for yv, dy in r["by_year"].items():
        print(f"  {yv}: " + R.fmt(dy))


if __name__ == "__main__":
    if sys.argv[1] == "place":
        place(int(sys.argv[2]))
    if sys.argv[1] == "selftest":
        selftest(int(sys.argv[2]))
    if sys.argv[1] == "blind-count":
        blind(True)
    if sys.argv[1] == "blind-run":
        blind(False)
    if sys.argv[1] == "cbcv":
        cbcv(int(sys.argv[2]))
    if sys.argv[1] == "bands":
        bands(int(sys.argv[2]), sys.argv[3])
    if sys.argv[1] == "models":
        models(int(sys.argv[sys.argv.index("--M") + 1]) if "--M" in sys.argv else 10)
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "cv":
        cv(int(sys.argv[sys.argv.index("--M") + 1]) if "--M" in sys.argv else 10)
