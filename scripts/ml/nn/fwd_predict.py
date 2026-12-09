"""前向きの検証: 保存済みの全体モデル（runs/ft_final/seed<k>_global.pt）で、新しく作った特徴量表（nn_fwd）のレースを予測し、
固定した閾値でレースを選んだときの的中数を出す。学習し直さない。

  python scripts/ml/nn/fwd_predict.py [--table data/ml/explore/nn_fwd] [--from 2026-11-02] [--to 2026-12-06]

1. 新しい表で 2025 のレースを予測し直し、保存済みの ft_final の予測（同じ race_id・馬番）と一致するかを見る（健全性）
2. 対象期間のレースを予測して <table>/runs/fwd/seed<k>_global_fwd.parquet に保存し、閾値ごとに集計する
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nnlib as L  # noqa: E402

ORIG = L.TABLE
THRESHOLDS = {"主 1.7853（事前登録）": 1.7852659225463867, "目標2.05": 1.8804, "目標2.10": 1.9563, "目標2.15": 2.0156}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(L.ROOT / "data/ml/explore/nn_fwd"))
    ap.add_argument("--from", dest="dfrom", default="2026-11-02")
    ap.add_argument("--to", default="2026-12-06")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--run", default="ft_final", help="全体モデルの run（seed<k>_global.pt と seed<k>_global_2025.parquet）")
    ap.add_argument("--drop-prefix", default="", help="run_ft.py で外した列（前日条件）")
    ap.add_argument("--t", default="", help="閾値を「名前=値,名前=値」で（省略時は馬体重ありの固定値）")
    args = ap.parse_args()
    th = dict(kv.split("=") for kv in args.t.split(",")) if args.t else THRESHOLDS
    th = {k: float(v) for k, v in th.items()}
    orig_meta = json.loads((ORIG / "meta.json").read_text(encoding="utf-8"))
    L.TABLE = Path(args.table)       # 以降の読み込みは新しい表から（nnlib・run_ft・select_rule は L.TABLE を呼ぶたびに見る）
    import run_ft  # noqa: E402
    import select_rule as SR  # noqa: E402
    rows, feats, meta = L.load_table()
    assert meta["num"] == orig_meta["num"] and meta["cat"] == orig_meta["cat"], "列が元の表と違う"
    drops = [p for p in args.drop_prefix.split(",") if p]
    meta["num"] = [c for c in meta["num"] if not any(c.startswith(p) for p in drops)]
    meta["cat"] = [c for c in meta["cat"] if not any(c.startswith(p) for p in drops)]
    split = run_ft.SPLIT
    tr_m = L.year_mask(rows, *split["train"])
    prep = L.Prep(meta["num"], meta["cat"]).fit(feats, tr_m)
    seq = run_ft.load_seq(rows, feats, meta["num"], tr_m, print)
    chk_m = L.year_mask(rows, "2025-01-01", "2025-12-31")
    fwd_m = L.year_mask(rows, args.dfrom, args.to)
    chk = L.make_races(rows, feats, prep, chk_m, seq)
    fwd = L.make_races(rows, feats, prep, fwd_m, seq)
    print("races 2025", len(chk.mask), "forward", len(fwd.mask), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = L.TrainCfg(**run_ft.CFG)
    out = L.TABLE / "runs" / f"fwd_{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    key_new = rows["race_id"].astype(str) + "_" + rows["umaban"].astype(str)
    orig_rows = pd.read_parquet(ORIG / "rows.parquet", columns=["race_id", "umaban"])
    key_orig = orig_rows["race_id"].astype(str) + "_" + orig_rows["umaban"].astype(str)
    for seed in [int(s) for s in args.seeds.split(",")]:
        model = L.RaceModel(prep.n_num, prep.cat_sizes, cfg.d, cfg.layers, cfg.heads, cfg.dropout, attn=cfg.attn,
                            seq_dim=chk.seq.shape[-1], seq_k=chk.seq.shape[-2], ds=cfg.ds,
                            seq_layers=cfg.seq_layers).to(device)
        model.load_state_dict(torch.load(ORIG / "runs" / args.run / f"seed{seed}_global.pt", map_location=device))
        sc = L.predict(model, chk, device)
        m = chk.mask.numpy()
        new = pd.Series(sc[m], index=key_new.to_numpy()[chk.row[m]])
        old = pd.read_parquet(ORIG / "runs" / args.run / f"seed{seed}_global_2025.parquet")
        old = pd.Series(old["score"].to_numpy(), index=key_orig.to_numpy()[old["row"].to_numpy()])
        j = new.index.intersection(old.index)
        diff = np.abs(new.loc[j].to_numpy() - old.loc[j].to_numpy())
        print(f"seed {seed} 健全性 2025: 共通 {len(j)}/{len(new)} 行、|差| 最大 {diff.max():.2e} 平均 {diff.mean():.2e}", flush=True)
        sc = L.predict(model, fwd, device)
        m = fwd.mask.numpy()
        pd.DataFrame({"row": fwd.row[m], "score": sc[m]}).to_parquet(out / f"seed{seed}_global_fwd.parquet", index=False)
    seeds = args.seeds.replace(",", "")
    df = SR.race_eh(f"runs/fwd_{args.run}/seed[{seeds}]_global_fwd")
    print(f"対象 {args.dfrom}〜{args.to}: {len(df)} レース、開催日 {df['date'].nunique()}、全体の的中 {df['hits'].mean():.3f}")
    for name, t in th.items():
        SR.report(df, t, name, vs_fs=True)


if __name__ == "__main__":
    main()
