"""前向きの検証: 保存済みの全体モデル（runs/ft_final/seed<k>_global.pt）で、新しく作った特徴量表（nn_fwd）のレースを予測し、
固定した閾値でレースを選んだときの的中数を出す。学習し直さない。

  python scripts/ml/nn/fwd_predict.py [--table data/ml/explore/nn_fwd] [--from 2026-11-02] [--to 2026-12-06]

1. 新しい表で 2025 のレースを予測し直し、保存済みの ft_final の予測（同じ race_id・馬番）と一致するかを見る（健全性）。
   行の組が違うか、|差| が --tol（既定 0。これまでの実行は種0〜2 のすべてで |差| 0）を超えたら止まる
2. 対象期間のレースを予測して <table>/runs/fwd_<run>/seed<k>_global_fwd.parquet に保存し、閾値ごとに集計する

閾値は select_rule.thresholds(--wf) から取る（目標 2.00 / 2.05 / 2.10 / 2.15）。--drop-prefix（前日条件）のときは
--wf wfp か --t を明示する（馬体重ありの閾値で前日条件の予測を測らないように）。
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(L.ROOT / "data/ml/explore/nn_fwd"))
    ap.add_argument("--from", dest="dfrom", default="2026-11-02")
    ap.add_argument("--to", default="2026-12-06")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--run", default="ft_final", help="全体モデルの run（seed<k>_global.pt と seed<k>_global_2025.parquet）")
    ap.add_argument("--drop-prefix", default="", help="run_ft.py で外した列（前日条件）")
    ap.add_argument("--wf", default="", choices=["", "wf", "wfp"],
                    help="閾値を決めた wf の系列（wf = 馬体重あり、wfp = 前日条件）。省略時は wf。--drop-prefix のときは必須")
    ap.add_argument("--t", default="", help="閾値を「名前=値,名前=値」で（--wf の代わり）")
    ap.add_argument("--tol", type=float, default=0.0, help="健全性の |差| の上限")
    args = ap.parse_args()
    if args.drop_prefix and not (args.wf == "wfp" or args.t):
        ap.error("--drop-prefix のときは --wf wfp（前日条件の閾値）か --t を指定する")
    seed_ids = [int(s) for s in args.seeds.split(",")]
    if any(not 0 <= s <= 9 for s in seed_ids):
        ap.error("--seeds は 0〜9（集計で seed[...] の1文字の glob にする）")
    import select_rule as SR  # noqa: E402  （L.TABLE を差し替える前に読む。閾値は元の表の wf から出す）
    if not args.t and len(set(seed_ids)) != SR.saved_rule(args.wf or "wf").get("n_seeds", SR.N_SEEDS):
        ap.error("閾値は種3本の平均で決めた。--seeds は3本にするか、--t で閾値を与える")
    if args.t:
        th = {k: float(v) for k, v in (kv.split("=") for kv in args.t.split(","))}
    else:
        ts = SR.thresholds(args.wf or "wf")
        th = {f"主 {ts[2.0]:.4f}（事前登録）": ts[2.0], **{f"目標{g:.2f}": ts[g] for g in (2.05, 2.10, 2.15)}}
    orig_meta = json.loads((ORIG / "meta.json").read_text(encoding="utf-8"))
    L.TABLE = Path(args.table)       # 以降の読み込みは新しい表から（nnlib・run_ft・select_rule は L.TABLE を呼ぶたびに見る）
    SR._R = None                     # 閾値を出すときに読んだ元の表の行を捨てる
    import run_ft  # noqa: E402
    rows, feats, meta = L.load_table()
    assert meta["num"] == orig_meta["num"] and meta["cat"] == orig_meta["cat"], "列が元の表と違う"
    drops = [p for p in args.drop_prefix.split(",") if p]
    meta["num"] = [c for c in meta["num"] if not any(c.startswith(p) for p in drops)]
    meta["cat"] = [c for c in meta["cat"] if not any(c.startswith(p) for p in drops)]
    split = run_ft.SPLIT
    tr_m = L.year_mask(rows, *split["train"])
    prep = L.Prep(meta["num"], meta["cat"]).fit(feats, tr_m)
    seq = run_ft.load_seq(rows, feats, meta["num"], tr_m, print, drops=drops)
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
    for seed in seed_ids:
        model = L.RaceModel(prep.n_num, prep.cat_sizes, cfg.d, cfg.layers, cfg.heads, cfg.dropout, attn=cfg.attn,
                            seq_dim=chk.seq.shape[-1], seq_k=chk.seq.shape[-2], ds=cfg.ds,
                            seq_layers=cfg.seq_layers).to(device)
        model.load_state_dict(torch.load(ORIG / "runs" / args.run / f"seed{seed}_global.pt", map_location=device))
        sc = L.predict(model, chk, device)
        m = chk.mask.numpy()
        new = pd.Series(sc[m], index=key_new.to_numpy()[chk.row[m]])
        old = pd.read_parquet(ORIG / "runs" / args.run / f"seed{seed}_global_2025.parquet")
        old = pd.Series(old["score"].to_numpy(), index=key_orig.to_numpy()[old["row"].to_numpy()])
        if set(new.index) != set(old.index) or new.index.has_duplicates:
            raise SystemExit(f"seed {seed} 健全性 2025: 行の組が保存済みの予測と違う（新 {len(new)} / 保存 {len(old)}、"
                             f"共通 {len(new.index.intersection(old.index))}）")
        diff = np.abs(new.to_numpy() - old.loc[new.index].to_numpy())
        print(f"seed {seed} 健全性 2025: {len(new)} 行、|差| 最大 {diff.max():.2e} 平均 {diff.mean():.2e}", flush=True)
        if diff.max() > args.tol:
            raise SystemExit(f"seed {seed} 健全性 2025: |差| {diff.max():.2e} が --tol {args.tol} を超えた。"
                             "新しい表の特徴量が保存済みのモデルの入力と違う")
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
