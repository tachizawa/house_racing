"""レース単位の NN を学習して、比較の年の的中数を出す。

  python scripts/ml/nn/run_nn.py --name set_pl --seeds 0,1,2 [--cfg '{"layers":2}']
  区切りの既定は探索用: 学習 2014〜2022 / early stopping 2023 / 比較 2024。
  --final で確認用: 学習 2014〜2023 / ES 2024 / 評価 2025 と 2026-01-04〜10-18。

予測は data/ml/explore/nn/runs/<name>/seed<k>_<期間>.parquet（row = 表の行番号, score）。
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

PERIODS = {
    "explore": {"train": ("2014-01-01", "2022-12-31"), "es": ("2023-01-01", "2023-12-31"),
                "eval": {"2024": ("2024-01-01", "2024-12-31")}},
    "final": {"train": ("2014-01-01", "2023-12-31"), "es": ("2024-01-01", "2024-12-31"),
              "eval": {"2025": ("2025-01-01", "2025-12-31"),
                       "2026": ("2026-01-04", "2026-10-18")}},
}


SEQX_COLS = ["rel_f_pf_ewm_diff", "rel_f_pf_ewm_pct", "rel_s_fig_best5_pct", "rel_s_fig_best5_diff",
             "rel_h_jockey_ae_diff", "rel_h_jockey_ae_recent_diff", "rel_o_str_mean3_diff",
             "x_rel_x_fig_ewm_pct", "rel_f_margin_mean3_pct", "s_fig_best5", "f_pf_ewm",
             "f_log_runs", "h_jockey_ae", "h_trainer_ae", "f_days_since", "t_oi_z", "t_best14_l1_rpct",
             "c_futan_rel" ]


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
    split = dict(PERIODS["final" if args.final else "explore"])
    if args.train_start:
        split["train"] = (args.train_start, split["train"][1])
    if args.train_end:
        split["train"] = (split["train"][0], args.train_end)
        assert json.loads(args.cfg).get("fixed"), "--train-end は ES の年を学習に含めうるので cfg の fixed と併用する"
        ev_start = min(v[0] for v in split["eval"].values())
        assert pd.Timestamp(args.train_end) < pd.Timestamp(ev_start), "--train-end が評価期間と重なっている"
    out = L.TABLE / "runs" / args.name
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
        seq = np.load(L.TABLE / f"{args.seqfile}.npy").astype(np.float32)
        v = seq[tr_m][..., 0] > 0.5           # 学習期間の行の、実在する過去走だけで標準化
        vals = seq[tr_m][v]
        mu, sd = vals.mean(0), vals.std(0)
        mu[0], sd[0] = 0.0, 1.0
        sd[sd < 1e-6] = 1.0
        valid = seq[..., :1] > 0.5
        seq = np.where(valid, (seq - mu) / sd, 0.0).astype(np.float16)
        seq[..., 0] = valid[..., 0]
        if args.seqx:
            # 過去走のレースの「その時点の」特徴量（表の行。過去走の日の as-of）と、そのレースの出走馬の平均
            race = rows["race_id"].to_numpy()
            fld = {}
            for c in ("s_fig_best5", "f_pf_ewm", "h_jockey_ae", "o_str_mean3"):
                fld[f"_fld_{c}"] = pd.Series(feats[c].to_numpy()).groupby(race).transform("mean").to_numpy()
            if args.seqx_set == "big":
                ped = ("rel_stx", "rel_st_", "rel_par", "rel_brd")
                big = [c for c in num if (c.startswith(("rel_", "x_rel_", "x_gap3_", "x_gapmax_"))
                                          or c.endswith(("_rpct", "_rdiff", "_gap3")))
                       and not c.startswith(ped)]
                xcols = list(dict.fromkeys(SEQX_COLS + big)) + list(fld)
            else:
                xcols = SEQX_COLS + list(fld)
            log(f"seqx {len(xcols)} columns")
            X = np.column_stack([feats[c].to_numpy(dtype=np.float32) if c in feats else fld[c]
                                 for c in xcols]).astype(np.float32)
            lo, hi = np.nanpercentile(X[tr_m], [0.5, 99.5], axis=0)
            Xc = np.clip(X, lo, hi)
            mu, sd = np.nanmean(Xc[tr_m], 0), np.nanstd(Xc[tr_m], 0)
            sd[~(sd > 1e-6)] = 1.0
            Z = np.nan_to_num((Xc - mu) / sd).astype(np.float32)
            sf = L.TABLE / f"{args.seqfile}_src.npy"
            src = np.load(sf if sf.exists() else L.TABLE / "seq_src.npy")
            assert src.shape[1] == seq.shape[1], (src.shape, seq.shape)
            has = (src >= 0)[..., None]
            ext = np.where(has, Z[np.maximum(src, 0)], 0.0).astype(np.float16)
            seq = np.concatenate([seq, has.astype(np.float16), ext], axis=-1)
            del X, Xc, Z, ext
        log(f"seq {seq.shape}")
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
        res = {"es_best": float(best), "sec": round(time.time() - t0)}
        es_in_train = pd.Timestamp(split["train"][1]) >= pd.Timestamp(split["es"][0])
        for k, rb in {"es": es, **evs}.items():
            sc = L.predict(model, rb, device)
            h = L.hits_at3(sc, rb.top3.numpy(), rb.mask.numpy())
            # ES の年を学習に含めたとき（--train-end）は、その年の値は学習した年の中の値なので残さない
            res[k] = float("nan") if (k == "es" and es_in_train) else float(h.mean())
            m = rb.mask.numpy()
            pd.DataFrame({"row": rb.row[m], "score": sc[m]}).to_parquet(
                out / f"seed{seed}_{k}.parquet", index=False)
        log(f"seed {seed} {json.dumps(res)}")
        results[seed] = res
    summary = {"cfg": asdict(L.TrainCfg(**base)), "drop": drops, "final": args.final,
               "seq": args.seq, "wseq": args.wseq,
               "results": results}
    (out / f"summary{'_final' if args.final else ''}.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
