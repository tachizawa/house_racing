"""全体で学習した NN（seqx_final と同じ設定）を、部分集合（競馬場・グレード）のレースで微調整する。

同じ種の全体モデルから分岐させるので、「微調整 − 全体」は同じ種・同じレースの対応比較になる。
微調整の設定は結果を見る前に固定（lr 1e-4 一定、4エポック、最後のエポックを採用、ES 年での選択なし）。

  python scripts/ml/nn/run_ft.py --name ft_final --seeds 0,1,2,3,4

出力（data/ml/explore/nn/runs/<name>/）:
  seed<k>_global_<期間>.parquet          全体モデル（評価期間の全レース）
  seed<k>_<subset>_<variant>_<期間>.parquet  微調整モデル（その部分集合のレースだけ）
  seed<k>_global.pt                       全体モデルの重み（後で別の微調整を試すため）
  seed<k>_global.json                     その重みを学習した設定（cfg・学習/ES の期間・外した列）。
                                          同じ --name で読み直すときに今の設定と照合し、違えば止まる（記録の無い以前の .pt は警告だけ）
  --smoke は .pt を読みも書きもせず、出力は runs/<name>_smoke/ に書く（本番の予測を1エポックの値で上書きしない）
期間: es（2024）/ 2025 / 2026（01-04〜10-18）/ late（2026-10-19〜11-08 と指定。結果があるのは 10-24〜11-01 の116レース。方向の確認だけ）
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nnlib as L  # noqa: E402

SPLIT = {"train": ("2014-01-01", "2023-12-31"), "es": ("2024-01-01", "2024-12-31"),
         "eval": {"2025": ("2025-01-01", "2025-12-31"), "2026": ("2026-01-04", "2026-10-18"),
                  "late": ("2026-10-19", "2026-11-08")}}
CFG = dict(d=128, layers=2, heads=8, dropout=0.4, attn=True, lr=5e-4, wd=0.05, epochs=40, bs=128,
           loss="pl+bce", patience=10, ds=64, seq_layers=2)
FT = {"lr": 1e-4, "epochs": 4, "bs": 64, "wd": 0.05}
VARIANTS = {"ft": "pl+bce", "fteh": "pl+bce+eh1.0"}


def subset_masks(rows: pd.DataFrame, feats: pd.DataFrame) -> dict[str, np.ndarray]:
    gt = pd.to_numeric(feats["grade_tier"], errors="coerce").to_numpy()
    jyo = rows["jyo_cd"].astype(str).to_numpy()
    fs = pd.to_numeric(rows["field_size"], errors="coerce").to_numpy()
    return {"tokyo": jyo == "05", "kyoto": jyo == "08", "graded": gt >= 6, "g1": gt == 8,
            "maiden": gt == 1, "small": fs <= 12}


def load_seq(rows, feats, num, tr_m, log, drops=()):
    """run_nn.py の --seq --seqx（base）と同じ前処理（nnlib.load_seq）。"""
    return L.load_seq(rows, feats, tr_m, seqfile="seq", seqx=True, seqx_set="base", num=num, drops=drops, log=log)


def ckpt_spec(drops) -> dict:
    """全体モデルの重みを決める設定。読み直すときにこれが一致しなければ別のモデル。"""
    return {"cfg": CFG, "train": list(SPLIT["train"]), "es": list(SPLIT["es"]), "drops": list(drops)}


def check_ckpt(ck: Path, drops, log) -> None:
    side = ck.with_suffix(".json")
    if not side.exists():
        log(f"注意: {ck.name} に学習時の設定の記録が無い（以前の実行）。照合せずに使う")
        return
    saved = json.loads(side.read_text(encoding="utf-8"))
    want = json.loads(json.dumps(ckpt_spec(drops)))
    if saved != want:
        diff = sorted(k for k in set(saved) | set(want) if saved.get(k) != want.get(k))
        raise SystemExit(f"{ck} は別の設定で学習した重み（違う項目: {diff}）。別の --name にするか、.pt を消してやり直す")


def finetune(model, rb: L.RaceBatch, loss_name: str, seed: int, device, log, va=None):
    m = copy.deepcopy(model)
    opt = torch.optim.AdamW(m.parameters(), lr=FT["lr"], weight_decay=FT["wd"])
    bias = math.log(3 / 11)
    R = len(rb.mask)
    gen = torch.Generator().manual_seed(seed)
    for ep in range(FT["epochs"]):
        if L.gpu_blocked():
            raise L.Interrupted()
        m.train()
        perm = torch.randperm(R, generator=gen)
        tot = 0.0
        for i in range(0, R, FT["bs"]):
            if L.gpu_blocked():
                raise L.Interrupted()
            b = perm[i:i + FT["bs"]]
            num, cat, mk = rb.num[b].to(device), rb.cat[b].to(device), rb.mask[b].to(device)
            rel, t3 = rb.rel[b].to(device), rb.top3[b].to(device)
            s = m(num, cat, mk, rb.seq[b].to(device), None)
            loss = L.pl_top3_loss(s, rel, mk) + L.bce_loss(s, t3, mk, bias)
            if loss_name.startswith("pl+bce+eh"):
                loss = loss - float(loss_name[len("pl+bce+eh"):]) * L.expected_hits(s, t3, mk).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        msg = f"  ft ep {ep} loss {tot / R:.4f}"
        if va is not None and len(va.mask):
            h = L.hits_at3(L.predict(m, va, device), va.top3.numpy(), va.mask.numpy()).mean()
            msg += f" (ES 年の部分集合 {h:.4f}、記録のみ・選択に使わない)"
        log(msg)
    return m


def save(out, name, model, rb, device):
    sc = L.predict(model, rb, device)
    mk = rb.mask.numpy()
    pd.DataFrame({"row": rb.row[mk], "score": sc[mk]}).to_parquet(out / f"{name}.parquet", index=False)
    return float(L.hits_at3(sc, rb.top3.numpy(), mk).mean()) if len(mk) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ft_final")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--subsets", default="tokyo,kyoto,graded,g1")
    ap.add_argument("--drop-prefix", default="", help="カンマ区切りの列の接頭辞を入力から外す（前日条件など。run_nn.py と同じ）")
    ap.add_argument("--smoke", action="store_true", help="動作確認だけ（全体1エポック・微調整1エポック）")
    ap.add_argument("--test-year", type=int, default=0,
                    help="ウォークフォワード: 学習 2014〜Y-2 / ES Y-1 / 評価 Y（期間名は test）")
    args = ap.parse_args()
    if args.test_year:
        y = args.test_year
        SPLIT["train"] = ("2014-01-01", f"{y - 2}-12-31")
        SPLIT["es"] = (f"{y - 1}-01-01", f"{y - 1}-12-31")
        SPLIT["eval"] = {"test": (f"{y}-01-01", f"{y}-12-31")}
    if args.smoke:
        CFG["epochs"], FT["epochs"] = 1, 1
    out = L.TABLE / "runs" / (f"{args.name}_smoke" if args.smoke else args.name)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    rows, feats, meta = L.load_table()
    drops = [p for p in args.drop_prefix.split(",") if p]
    num = [c for c in meta["num"] if not any(c.startswith(p) for p in drops)]
    cat = [c for c in meta["cat"] if not any(c.startswith(p) for p in drops)]
    tr_m = L.year_mask(rows, *SPLIT["train"])
    es_m = L.year_mask(rows, *SPLIT["es"])
    prep = L.Prep(num, cat).fit(feats, tr_m)
    seq = load_seq(rows, feats, num, tr_m, log, drops=drops)
    subs = {k: v for k, v in subset_masks(rows, feats).items() if k in [x for x in args.subsets.split(",") if x]}
    periods = {"es": SPLIT["es"], **SPLIT["eval"]}
    tr = L.make_races(rows, feats, prep, tr_m, seq)
    es = L.make_races(rows, feats, prep, es_m, seq)
    evs = {p: L.make_races(rows, feats, prep, L.year_mask(rows, *v), seq) for p, v in periods.items()}
    sub_tr = {k: L.make_races(rows, feats, prep, tr_m & m, seq) for k, m in subs.items()}
    # 京都は 2021〜2022年にレースが無い。空の組は作らない
    sub_ev = {(k, p): L.make_races(rows, feats, prep, L.year_mask(rows, *v) & m, seq)
              for k, m in subs.items() for p, v in periods.items()
              if (L.year_mask(rows, *v) & m).any()}
    del seq, feats
    import gc
    gc.collect()
    log(f"num {len(num)} cat {len(cat)} drop {drops}")
    log("races train " + str(len(tr.mask)) + " " + " ".join(f"{k}:{len(v.mask)}" for k, v in sub_tr.items()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in [int(s) for s in args.seeds.split(",")]:
        t0 = time.time()
        ck = out / f"seed{seed}_global.pt"
        cfg = L.TrainCfg(**{**CFG, "seed": seed})
        while True:
            L.wait_until_gpu_free(log)
            try:
                if ck.exists() and not args.smoke:
                    check_ckpt(ck, drops, log)
                    model = L.RaceModel(prep.n_num, prep.cat_sizes, cfg.d, cfg.layers, cfg.heads, cfg.dropout,
                                        attn=cfg.attn, seq_dim=tr.seq.shape[-1], seq_k=tr.seq.shape[-2],
                                        ds=cfg.ds, seq_layers=cfg.seq_layers).to(device)
                    model.load_state_dict(torch.load(ck, map_location=device))
                    log(f"seed {seed}: 全体モデルを {ck.name} から読み込み")
                else:
                    model, best = L.train_model(cfg, prep, tr, es, device, log=log)
                    if not args.smoke:      # 1エポックの重みを後の本番の実行に読ませない
                        torch.save(model.state_dict(), ck)
                        ck.with_suffix(".json").write_text(json.dumps(ckpt_spec(drops), indent=1), encoding="utf-8")
                res = {"global": {p: save(out, f"seed{seed}_global_{p}", model, rb, device)
                                  for p, rb in evs.items()}}
                for k in subs:
                    for vname, loss_name in VARIANTS.items():
                        torch.manual_seed(seed)
                        ftm = finetune(model, sub_tr[k], loss_name, seed, device, log, va=sub_ev.get((k, "es")))
                        res[f"{k}_{vname}"] = {p: save(out, f"seed{seed}_{k}_{vname}_{p}", ftm,
                                                       sub_ev[(k, p)], device) for p in periods if (k, p) in sub_ev}
                        del ftm
                break
            except L.Interrupted:
                torch.cuda.empty_cache()
        log(f"seed {seed} {round(time.time() - t0)}s {json.dumps(res)}")
    (out / "ft_cfg.json").write_text(json.dumps({"cfg": CFG, "ft": FT, "variants": VARIANTS,
                                                 "split": SPLIT}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
