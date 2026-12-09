"""予想するレースを選ぶ規則（NN の期待的中数 eh_n ≥ T）を決めて、固定し、当てる。

eh_n: 種ごとの生の出力から P(3着以内) = sigmoid(score + log(3/11))（BCE 頭の値）を出し、種で平均し、
      レース内で合計が 3 になるよう正規化して、スコア上位3頭について足したもの。
      較正はされていない（実際の的中より約 0.09 低く出る）。順位づけの指標として使う。
      T は絶対値なので、平均する種の本数（既定 3本）も規則の一部。

  python scripts/ml/nn/select_rule.py fit                          # wf2019〜wf2023（種0〜2）だけで T を決めて select_rule.json に保存
  python scripts/ml/nn/select_rule.py apply RUN [SEEDS] PERIOD ... # 固定した T を当てる（例 apply ft_final "[0-2]" global_2025 global_2026）
  python scripts/ml/nn/select_rule.py fit-on RUN PERIOD [PERIOD ...] # 別の run の1期間で T を決め、残りの期間に当てる
  python scripts/ml/nn/select_rule.py curve [--wf wfp] RUN:SEEDS:PERIOD ...  # 目標 2.00〜2.15 の T（<wf>2019〜2023 で決める）ごとに当てる

区間は開催日ごとにまとめたブートストラップ（同じ日のレースの揺れを含む）。
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nnlib as L  # noqa: E402

RULE = L.TABLE / "select_rule.json"
MIN_RACES = 200   # 上位の少数レースの揺れで T が決まらないように
WF_YEARS = range(2019, 2024)


def race_eh(pattern: str) -> pd.DataFrame:
    # seed*_es は seed0_g1_ft_es（微調整）も拾うので、「seed<数字>_<期間>」だけに絞る
    period = pattern.rsplit("_", 1)[-1] if "_global_" not in pattern else pattern.split("_global_")[-1]
    files = sorted(f for f in glob.glob(str(L.TABLE / pattern) + ".parquet")
                   if re.fullmatch(r"seed\d+_(global_)?" + re.escape(period) + r"\.parquet", Path(f).name))
    assert files, pattern
    ps = [pd.read_parquet(f).set_index("row")["score"] for f in files]
    idx = ps[0].index
    for p in ps[1:]:
        assert p.index.equals(idx), "種ごとの行がそろっていない"
    z = sum((p - p.groupby(_rid(idx)).transform("mean")) / p.groupby(_rid(idx)).transform("std").replace(0, 1)
            for p in ps) / len(ps)
    q = sum(1 / (1 + np.exp(-(p + np.log(3 / 11)))) for p in ps) / len(ps)
    r = _rows().loc[idx]
    df = pd.DataFrame({"race": r["race_id"].to_numpy(), "z": z.to_numpy(), "q": q.to_numpy(),
                       "t": r["target_top3"].fillna(0).to_numpy(), "u": r["umaban"].astype(str).to_numpy()})
    df["qn"] = df["q"] * 3 / df.groupby("race")["q"].transform("sum")
    # 上位3頭の並べ方: 既定は PL のスコア（z）。KEIBA_RANK_BY=q なら BCE 頭の P(3着以内) の順（期待的中数を最大にする選び方）
    key = "q" if os.environ.get("KEIBA_RANK_BY") == "q" else "z"
    df = df.sort_values(["race", key, "u"], ascending=[True, False, True], kind="mergesort")
    top = df[df.groupby("race").cumcount() < 3]
    out = pd.DataFrame({"hits": top.groupby("race")["t"].sum(), "eh_n": top.groupby("race")["qn"].sum()})
    out["date"] = _rows().groupby("race_id")["race_date"].first().reindex(out.index)
    out["fs"] = df.groupby("race").size().reindex(out.index)   # 予測のある出走馬の数（取消・除外を除いた頭数）
    out["n_seeds"] = len(files)
    return out


_R = None


def _rows():
    global _R
    if _R is None:
        _R = pd.read_parquet(L.TABLE / "rows.parquet", columns=["race_id", "race_date", "target_top3", "umaban"])
    return _R


def _rid(idx):
    return _rows().loc[idx, "race_id"].to_numpy()


def boot_day(s: pd.DataFrame, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """開催日をまとめて引き直すブートストラップ（選んだレースの平均的中数の 95% 区間）。"""
    if len(s) == 0:
        return np.nan, np.nan
    g = s.groupby("date")["hits"].agg(["sum", "size"])
    sm, sz = g["sum"].to_numpy(), g["size"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    m = sm[idx].sum(1) / sz[idx].sum(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def choose_t(df: pd.DataFrame, target: float = 2.0) -> tuple[float, int, float]:
    d = df.sort_values("eh_n", ascending=False, kind="mergesort")
    cm = d["hits"].expanding().mean().to_numpy()
    ok = np.flatnonzero((cm >= target) & (np.arange(len(d)) + 1 >= MIN_RACES))
    assert len(ok), f"平均 {target} に届くカバー率が無い"
    k = ok[-1] + 1
    return float(d["eh_n"].iloc[k - 1]), k, k / len(d)


def fs_baseline(df: pd.DataFrame, n: int) -> float:
    """同じ n レースを頭数の少ない順に選んだときの平均的中数。境界の頭数の組は、その組の平均で按分する。"""
    g = df.groupby("fs")["hits"].agg(["sum", "size"]).sort_index()
    tot, left = 0.0, n
    for _, r in g.iterrows():
        take = min(left, r["size"])
        tot += take * r["sum"] / r["size"]
        left -= take
        if left <= 0:
            break
    return tot / n


def boot_rule_vs_fs(df: pd.DataFrame, t: float, n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    """開催日を引き直して「規則 − 同数の頭数順」の 95% 区間。"""
    days = df["date"].to_numpy()
    uniq, inv = np.unique(days, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        b = df.iloc[pick]
        s = b[b["eh_n"] >= t]
        if len(s) == 0:
            continue
        out.append(s["hits"].mean() - fs_baseline(b, len(s)))
    return tuple(np.percentile(out, [2.5, 97.5]))


def report(df: pd.DataFrame, t: float, label: str, vs_fs: bool = False):
    s = df[df["eh_n"] >= t]
    lo, hi = boot_day(s)
    line = (f"{label:30s} 全 {len(df):5d}R {df['hits'].mean():.3f} | 選んだ {len(s):5d}R ({len(s)/len(df):.3f}) "
            f"的中 {s['hits'].mean():.3f} [{lo:.3f}, {hi:.3f}]")
    if vs_fs and len(s):
        fb = fs_baseline(df, len(s))
        dlo, dhi = boot_rule_vs_fs(df, t)
        line += (f" | 同数の頭数順 {fb:.3f}、規則 − 頭数 {s['hits'].mean() - fb:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
                 f" | 頭数の平均 {s['fs'].mean():.1f}")
    print(line)
    return s


def wf_table(prefix: str = "wf") -> pd.DataFrame:
    return pd.concat([race_eh(f"runs/{prefix}{y}/seed[0-2]_global_test").assign(year=y) for y in WF_YEARS])


def main(argv):
    if argv[0] == "fit":
        df = wf_table()
        t, k, cov = choose_t(df)
        rule = {"T": t, "fit_on": "wf2019-2023 seed0-2 global_test", "n_seeds": 3, "fit_races": len(df),
                "fit_selected": int(k), "fit_coverage": float(cov),
                "fit_hits": float(df[df["eh_n"] >= t]["hits"].mean())}
        RULE.write_text(json.dumps(rule, indent=1), encoding="utf-8")
        print(json.dumps(rule, indent=1))
    elif argv[0] == "fit-on":
        df = race_eh(f"runs/{argv[1]}/seed*_{argv[2]}")
        t, k, cov = choose_t(df)
        print(f"T={t:.4f} k={k} coverage={cov:.3f} (fit on {argv[1]} {argv[2]}, {df['n_seeds'].iloc[0]} seeds)")
        for p in argv[3:]:
            report(race_eh(f"runs/{argv[1]}/seed*_{p}"), t, f"{argv[1]} {p}")
    elif argv[0] == "apply":
        t = json.loads(RULE.read_text(encoding="utf-8"))["T"]
        run, seeds = argv[1], (argv[2] if argv[2].startswith("[") else "[0-2]")
        periods = [p for p in argv[2:] if not p.startswith("[")]
        both = []
        for p in periods:
            df = race_eh(f"runs/{run}/seed{seeds}_{p}")
            both.append(report(df, t, f"{run} {p} 種{df['n_seeds'].iloc[0]}本"))
        if len(both) > 1:
            s = pd.concat(both)
            lo, hi = boot_day(s)
            print(f"{'合算':30s} 選んだ {len(s)}R 的中 {s['hits'].mean():.3f} [{lo:.3f}, {hi:.3f}]")
    elif argv[0] == "curve":
        # --wf PREFIX で T を決めるウォークフォワードの系列を変える（前日条件は wfp）
        prefix = "wf"
        if "--wf" in argv:
            i = argv.index("--wf")
            prefix = argv[i + 1]
            argv = argv[:i] + argv[i + 2:]
        wf = wf_table(prefix)
        targets = [2.0, 2.05, 2.10, 2.15]
        ts = {g: choose_t(wf, g) for g in targets}
        for g, (t, k, cov) in ts.items():
            yr = wf[wf["eh_n"] >= t].groupby("year")["hits"].mean().round(3).to_dict()
            print(f"目標 {g:.2f}: T={t:.4f} wf カバー率 {cov:.3f}（{k}R）年別（T を決めた年そのもの） {yr}")
            # 1年抜き: 残り4年で T を決め、抜いた年に当てる
            lo_res = {}
            for y in WF_YEARS:
                ty, _, _ = choose_t(wf[wf["year"] != y], g)
                sy = wf[(wf["year"] == y) & (wf["eh_n"] >= ty)]
                lo_res[y] = f"{sy['hits'].mean():.3f}({len(sy)}R)"
            print(f"           1年抜き {lo_res}")
        for spec in argv[1:]:
            run, seeds, period = spec.split(":")
            df = race_eh(f"runs/{run}/seed{seeds}_{period}")
            for g, (t, _, _) in ts.items():
                report(df, t, f"{run} {period} 目標{g:.2f}", vs_fs=True)


if __name__ == "__main__":
    main(sys.argv[1:])
