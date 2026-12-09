"""レース単位の NN を学習して、比較の年の的中数を出す。

  python scripts/ml/nn/run_nn.py --name set_pl --seeds 0,1,2 [--cfg '{"layers":2}']
  区切りの既定は探索用: 学習 2014〜2022 / early stopping 2023 / 比較 2024。
  --final で確認用: 学習 2014〜2023 / ES 2024 / 評価 2025 と 2026-01-04〜10-18。

予測は data/ml/explore/nn/runs/<name>/seed<k>_<期間>.parquet（row = 表の行番号, score）。
探索用と --final は同じ --name に混ぜない（seed<k>_es.parquet が上書きされるので止める）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nnlib as L  # noqa: E402
from nnlib import SEQX_COLS  # noqa: E402,F401  （以前の import 先の互換）

PERIODS = {
    "explore": {"train": ("2014-01-01", "2022-12-31"), "es": ("2023-01-01", "2023-12-31"),
                "eval": {"2024": ("2024-01-01", "2024-12-31")}},
    "final": {"train": ("2014-01-01", "2023-12-31"), "es": ("2024-01-01", "2024-12-31"),
              "eval": {"2025": ("2025-01-01", "2025-12-31"),
                       "2026": ("2026-01-04", "2026-10-18")}},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--train-start", default="", help="学習の開始日を変える（例 2011-01-01）")
    ap.add_argument("--train-end", default="", help="学習の終わりの日を変える（cfg の fixed と併用。ES の年と重なるなら ES は使わないこと）")
    ap.add_argument("--add", default="", help="追加の特徴量ファイル（カンマ区切り。例 h2h）")
    ap.add_argument("--drop-prefix", default="", help="カンマ区切りの列の接頭辞を入力から外す")
    ap.add_argument("--seq", action="store_true", help="過去走の系列（seq.npy）も入力にする")
    ap.add_argument("--seqfile", default="seq", help="系列のファイル名（seq / seq2）")
    ap.add_argument("--wseq", action="store_true", help="調教の生の系列（wseq.npy、build_wseq.py）も入力にする")
    ap.add_argument("--pretrain-from", default="",
                    help="系列のエンコーダの事前学習に使う行の開始日（終わりは学習期間の終わり）。cfg の pretrain_epochs と併用")
    ap.add_argument("--seqx-set", default="base", help="seqx の列: base（22列）/ big（レース内の差の列すべて。血統を除く）")
    ap.add_argument("--seqx", action="store_true",
                    help="系列の各過去走に、その過去のレースの時点の特徴量（表の行）を足す（--seq と併用）")
    args = ap.parse_args()
    if not args.seq:
        unused = [f for f, on in [("--seqx", args.seqx), ("--seqx-set", args.seqx_set != "base"),
                                  ("--pretrain-from", bool(args.pretrain_from)), ("--seqfile", args.seqfile != "seq")] if on]
        if unused:
            ap.error(f"{', '.join(unused)} は --seq と併用する（--seq が無いと使われない）")
    if args.seqx_set != "base" and not args.seqx:
        ap.error("--seqx-set は --seqx と併用する")
    split = dict(PERIODS["final" if args.final else "explore"])
    if args.train_start:
        split["train"] = (args.train_start, split["train"][1])
    if args.train_end:
        split["train"] = (split["train"][0], args.train_end)
        if not json.loads(args.cfg).get("fixed"):
            ap.error("--train-end は ES の年を学習に含めうるので cfg の fixed と併用する")
        ev_start = min(v[0] for v in split["eval"].values())
        if pd.Timestamp(args.train_end) >= pd.Timestamp(ev_start):
            ap.error("--train-end が評価期間と重なっている")
    out = L.TABLE / "runs" / args.name
    # 探索用は seed<k>_2024、--final は seed<k>_2025 / _2026 を書く。もう一方の予測（途中で落ちた実行を含む）があれば止める
    other = [f"seed*_{p}.parquet" for p in PERIODS["explore" if args.final else "final"]["eval"]]
    found = [f.name for g in other for f in out.glob(g)]
    if found:
        ap.error(f"{out} には{'探索用' if args.final else ' --final'}の予測（{found[0]} など）がある。"
                 "seed<k>_es.parquet が上書きされるので別の --name にする")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    rows, feats, meta = L.load_table(add=[a for a in args.add.split(",") if a])
    drops = [p for p in args.drop_prefix.split(",") if p]
    num = [c for c in meta["num"] if not any(c.startswith(p) for p in drops)]
    cat = [c for c in meta["cat"] if not any(c.startswith(p) for p in drops)]
    tr_m = L.year_mask(rows, *split["train"])
    es_m = L.year_mask(rows, *split["es"])
    prep = L.Prep(num, cat).fit(feats, tr_m)
    log(f"num {len(num)} (+flags {len(prep.flag_cols)}) cat {len(cat)}")
    seq = None
    if args.seq:
        # 前処理は nnlib.load_seq（run_ft.py と共通）。--drop-prefix に当たる列は seqx にも入れない
        seq = L.load_seq(rows, feats, tr_m, seqfile=args.seqfile, seqx=args.seqx, seqx_set=args.seqx_set,
                         num=num, drops=drops, log=log)
    pre = None
    if args.pretrain_from and seq is not None:
        pm = L.year_mask(rows, args.pretrain_from, split["train"][1]) & (seq[:, 0, 0] > 0.5)
        rk = pd.to_numeric(rows["result_rank"], errors="coerce").to_numpy(dtype=np.float32)
        fs = pd.to_numeric(rows["field_size"], errors="coerce").to_numpy(dtype=np.float32)
        t3 = np.nan_to_num(rows["target_top3"].to_numpy(dtype=np.float32))
        frac = np.where((rk > 0) & ((t3 == 1) | (rk > 3)), (rk - 1) / np.maximum(fs - 1, 1), 1.0)
        frac = np.clip(np.nan_to_num(frac, nan=1.0), 0, 1).astype(np.float32)
        pre = {"seq": np.ascontiguousarray(seq[pm]), "rank": frac[pm], "top3": t3[pm]}
        log(f"pretrain rows {pm.sum()} ({args.pretrain_from}〜{split['train'][1]})")
    wseq = None
    if args.wseq:
        wseq = np.load(L.TABLE / "wseq.npy").astype(np.float32)
        wv = wseq[tr_m][..., 0] > 0.5           # 学習期間の行の、実在する調教だけで標準化
        vals = wseq[tr_m][wv]
        wmu, wsd = vals.mean(0), vals.std(0)
        wmu[0], wsd[0] = 0.0, 1.0
        wsd[wsd < 1e-6] = 1.0
        valid_w = wseq[..., :1] > 0.5
        wseq = np.where(valid_w, (wseq - wmu) / wsd, 0.0).astype(np.float16)
        wseq[..., 0] = valid_w[..., 0]
        log(f"wseq {wseq.shape}")
    tr = L.make_races(rows, feats, prep, tr_m, seq, wseq)
    es = L.make_races(rows, feats, prep, es_m, seq, wseq)
    evs = {k: L.make_races(rows, feats, prep, L.year_mask(rows, *v), seq, wseq)
           for k, v in split["eval"].items()}
    del wseq
    del seq, feats
    import gc
    gc.collect()
    log(f"races train {len(tr.mask)} es {len(es.mask)} "
        + " ".join(f"{k} {len(v.mask)}" for k, v in evs.items()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = json.loads(args.cfg)
    results = {}
    for seed in [int(s) for s in args.seeds.split(",")]:
        L.wait_until_gpu_free(log)
        cfg = L.TrainCfg(**{**base, "seed": seed})
        t0 = time.time()
        while True:
            L.wait_until_gpu_free(log)
            try:
                model, best = L.train_model(cfg, prep, tr, es, device, log=log, pre=pre)
                break
            except L.Interrupted:
                torch.cuda.empty_cache()
        es_in_train = pd.Timestamp(split["train"][1]) >= pd.Timestamp(split["es"][0])
        # ES の年を学習に含めたとき（--train-end）は、その年の値は学習した年の中の値なので、的中数も予測も残さない
        res = {"es_best": float("nan") if es_in_train else float(best), "sec": round(time.time() - t0)}
        for k, rb in {"es": es, **evs}.items():
            if k == "es" and es_in_train:
                res[k] = float("nan")
                (out / f"seed{seed}_es.parquet").unlink(missing_ok=True)   # 前の実行の ES の予測を残さない
                continue
            sc = L.predict(model, rb, device)
            h = L.hits_at3(sc, rb.top3.numpy(), rb.mask.numpy())
            res[k] = float(h.mean())
            m = rb.mask.numpy()
            pd.DataFrame({"row": rb.row[m], "score": sc[m]}).to_parquet(
                out / f"seed{seed}_{k}.parquet", index=False)
        log(f"seed {seed} {json.dumps(res)}")
        results[seed] = res
    summary = {"cfg": asdict(L.TrainCfg(**base)), "drop": drops, "final": args.final,
               "seq": args.seq, "wseq": args.wseq, "split": split, "args": vars(args),
               "results": results}
    (out / f"summary{'_final' if args.final else ''}.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
