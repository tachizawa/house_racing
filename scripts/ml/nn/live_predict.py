"""まだ走っていないレースを保存済みの NN で予測し、選択規則（eh_n ≥ T）で選ぶ。

  python scripts/ml/nn/live_predict.py --make-ref ftp_final     # CPU の 2025 年の参照を作る（初回だけ）

予測は常に CPU。健全性 2025: 今の表で 2025 年を予測し直し、参照（元の表の CPU の予測）と行の組・値が完全に
一致することを確かめる（fwd_predict.py と同じ考え方。表の特徴量が学習時の入力と違えば止まる）。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_lib as LL  # noqa: E402
import nnlib as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
ORIG = ROOT / "data/ml/explore/nn"
LIVE = ROOT / "data/ml/live"
RACE_DIR = ROOT / "data/_40y"


class CheckFailed(RuntimeError):
    """検査の失敗（nn_picks は終了コード 2）。"""


def _abs(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _keys(rows: pd.DataFrame) -> pd.Series:
    return rows["race_id"].astype(str) + "_" + rows["umaban"].astype(str)


def _prepare(table: Path, drops: list[str]):
    """表を読み、drops（接頭辞）を除いて Prep を学習期間で fit し、系列も作る。L.TABLE は呼び出し側で戻す。"""
    import run_ft
    L.TABLE = Path(table)
    rows, feats, meta = L.load_table()
    meta["num"] = [c for c in meta["num"] if not any(c.startswith(p) for p in drops)]
    meta["cat"] = [c for c in meta["cat"] if not any(c.startswith(p) for p in drops)]
    tr_m = L.year_mask(rows, *run_ft.SPLIT["train"])
    prep = L.Prep(meta["num"], meta["cat"]).fit(feats, tr_m)
    seq = run_ft.load_seq(rows, feats, meta["num"], tr_m, print, drops=drops)
    return rows, feats, meta, prep, seq


def _load_net(model: dict, seed: int, batch, prep):
    import torch
    import run_ft
    cfg = L.TrainCfg(**run_ft.CFG)
    dev = torch.device("cpu")
    net = L.RaceModel(prep.n_num, prep.cat_sizes, cfg.d, cfg.layers, cfg.heads, cfg.dropout, attn=cfg.attn,
                      seq_dim=batch.seq.shape[-1], seq_k=batch.seq.shape[-2], ds=cfg.ds,
                      seq_layers=cfg.seq_layers).to(dev)
    net.load_state_dict(torch.load(_abs(model["weights"][str(seed)]), map_location=dev))
    return net, dev


def _predict_rows(model: dict, seed: int, batch, prep) -> pd.Series:
    """batch の馬ごとの点数。index = rows の行番号（位置）。"""
    net, dev = _load_net(model, seed, batch, prep)
    sc = L.predict(net, batch, dev)
    m = batch.mask.numpy()
    return pd.Series(sc[m], index=batch.row[m])


def sanity_2025(model: dict, rows, feats, meta, prep, seq) -> dict:
    """今の表で 2025 年を CPU で予測し、参照と比べる（行の組が同じで |差| = 0）。違えば CheckFailed。"""
    chk = L.make_races(rows, feats, prep, L.year_mask(rows, "2025-01-01", "2025-12-31"), seq)
    key = _keys(rows).to_numpy()
    out = {}
    for seed in model["seeds"]:
        ref_path = _abs(model["ref_2025"][str(seed)])
        if not ref_path.exists():
            raise CheckFailed(f"参照 {ref_path} が無い。--make-ref {model['id']} で作る")
        s = _predict_rows(model, seed, chk, prep)
        new = pd.Series(s.to_numpy(), index=key[s.index.to_numpy()])
        ref = pd.read_parquet(ref_path)
        old = pd.Series(ref["score"].to_numpy(), index=ref["key"].to_numpy())
        if set(new.index) != set(old.index) or new.index.has_duplicates:
            raise CheckFailed(f"seed {seed} 健全性 2025: 行の組が参照と違う（新 {len(new)} / 参照 {len(old)}、"
                              f"共通 {len(new.index.intersection(old.index))}）")
        diff = np.abs(new.to_numpy().astype(np.float64) - old.loc[new.index].to_numpy().astype(np.float64))
        out[str(seed)] = {"rows": int(len(new)), "max_abs_diff": float(diff.max())}
        print(f"seed {seed} 健全性 2025: {len(new)} 行、|差| 最大 {diff.max():.2e}", flush=True)
        if diff.max() != 0:
            raise CheckFailed(f"seed {seed} 健全性 2025: |差| {diff.max():.2e} が 0 でない。"
                              "今の表の特徴量が保存済みのモデルの入力と違う")
    return out


def result_for_empty_day(day: str, model: dict, fetched_at: str, status: str = "no_races", **extra) -> dict:
    res = {"status": status, "date": day, "created_at": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
           "fetched_at": fetched_at, "model_id": model.get("id"), "t_main": model.get("t_main"),
           "t_sub": model.get("t_sub"), "versions": {}, "sanity": None, "scratch_verified": False,
           "scratches_count": None, "scratches_not_found": [], "dedupe": model.get("dedupe"), "races_total": 0, "races_target": 0, "races_with_result": 0,
           "races_not_final": 0, "picks": []}
    res.update(extra)
    return res


def _races_on_day(race_version: str, day: str) -> tuple[int, pd.DataFrame]:
    """live の版の races.csv にある、その日の平地（障害を除く）のレース数と、その日の races の行。"""
    races = pd.read_csv(RACE_DIR / "versions" / race_version / "races.csv", dtype=str)
    d = pd.Timestamp(day)
    races = races[(races["year"] == str(d.year)) & (races["monthday"] == f"{d.month:02d}{d.day:02d}")]
    races = races[races["track_kind"].isin(["turf", "dirt"])]
    return len(races), races


def target_day_not_found(bj: dict, day: str) -> list:
    """build.json の取消のうち、対象日の race_id で版のどの馬にも当たらなかった組（race_id, 馬番）。

    scratches_not_found が無い古い build は scratches_unmatched（結果のある行に当たった組も含む）で代える
    （止める側に倒す）。ピン留め（どちらも null）は取消を適用していないので空。
    """
    lst = bj.get("scratches_not_found")
    if lst is None and "scratches_not_found" not in bj:
        lst = bj.get("scratches_unmatched")
    day8 = day.replace("-", "")
    return [list(k) for k in (lst or []) if str(k[0]).startswith(day8)]


def predict_day(build_dir: Path, day: str, model: dict) -> dict:
    build_dir = Path(build_dir)
    bj = json.loads((build_dir / "build.json").read_text(encoding="utf-8"))
    if bj.get("status") != "complete":
        raise CheckFailed(f"build {build_dir} は完成していない（status={bj.get('status')}）")
    n_day, races_day = _races_on_day(bj["race_version"], day)
    versions = {"race": bj["race_version"], "training": bj["training_version"],
                "dataset": bj["dataset_id"], "table": build_dir.name}
    not_found = target_day_not_found(bj, day)
    base = dict(scratch_verified=bj.get("scratches_fetched") is True,
                scratches_count=bj.get("scratches_count"), scratches_not_found=not_found,
                dedupe=bj.get("dedupe"), versions=versions)
    saved = L.TABLE
    try:
        rows, feats, meta, prep, seq = _prepare(build_dir, model["drops"])
        sanity = sanity_2025(model, rows, feats, meta, prep, seq)
        mask, info = LL.target_mask(rows, day, n_day)
        hits_mode = False
        if info["races_target"] == 0 and info["races_with_result"] > 0:
            mask = LL.all_done_mask(rows, day)
            hits_mode = bool(mask.any())
        res = result_for_empty_day(day, model, bj.get("fetched_at"), sanity=sanity, **base, **info)
        if not mask.any():
            res["status"] = "not_final" if n_day > 0 else "no_races"
            return res
        # 検査: 対象日の取消・除外（0B14）が版のどの馬にも当たらなければ、取消が頭数・相対値に効いていない
        if not_found:
            raise CheckFailed(f"対象日の取消・除外 {len(not_found)} 件が出馬表の馬に当たらない"
                              f"（race_id・馬番）: {not_found[:10]}")
        # 検査: 対象の行で全部欠損なのに、普通は入っている列
        cols = list(meta["num"]) + list(meta["cat"])
        d = pd.Timestamp(day)
        ref = (rows["has_result"].astype(bool) & (rows["race_date"] < d)
               & (rows["race_date"] >= d - pd.Timedelta(days=28))).to_numpy()
        bad = LL.suspicious_missing(feats, mask, ref, cols)
        if bad:
            raise CheckFailed(f"対象の行で全部欠損なのに参照の行では入っている列: {bad}")
        fwd = L.make_races(rows, feats, prep, mask, seq)
        ps = []
        for sd in model["seeds"]:
            s_ = _predict_rows(model, sd, fwd, prep)
            ps.append(pd.Series(s_.to_numpy(), index=rows.index[s_.index.to_numpy()]))
        out = LL.pick_races(ps, rows, model["t_main"], model["t_sub"])
        fs_rows = rows[mask].groupby("race_id")["field_size"].first().reindex(out.index)
        wrong = out.index[(out["fs"] != fs_rows).to_numpy()]
        if len(wrong):
            raise CheckFailed(f"予測した頭数と出馬表の頭数が違うレース: {list(wrong)[:5]}")
    finally:
        L.TABLE = saved
    names = races_day.set_index("race_id")["race_name"].to_dict()
    first = rows[mask].groupby("race_id").first()
    bamei = rows[mask].set_index(["race_id", "umaban"])["bamei"].to_dict()
    picks = []
    for rid, r in out[out["tier"] != ""].sort_values("eh_n", ascending=False).iterrows():
        f = first.loc[rid]
        picks.append({
            "race_id": rid, "jyo": f["jyo_cd"], "race_num": int(rid[-2:]),
            "race_name": names.get(rid) if isinstance(names.get(rid), str) else "",
            "kyori_m": int(f["kyori_m"]), "track_kind": f["track_kind"], "field_size": int(f["field_size"]),
            "eh_n": float(r["eh_n"]), "tier": r["tier"],
            "hits": int(r["hits"]) if hits_mode else None,
            "horses": [{"umaban": u, "bamei": bamei.get((rid, u), ""), "qn": q}
                       for u, q in zip(r["picks"], r["picks_qn"])]})
    res["status"] = "ok"
    res["picks"] = picks
    res["races_target"] = len(out)
    if hits_mode:
        sel = out[out["tier"] != ""]
        res["hits"] = (f"選択 {len(sel)} レースの平均 {sel['hits'].mean():.3f} 頭" if len(sel) else "選択なし") \
            + f"（全 {len(out)} レースの平均 {out['hits'].mean():.3f} 頭）"
    return res


def make_ref(model_id: str) -> int:
    """元の表で 2025 年を CPU で予測して参照を書く。既にあれば書かずに CPU どうしの差を出す。"""
    model = LL.load_model(LIVE, model_id)
    saved = L.TABLE
    try:
        rows, feats, meta, prep, seq = _prepare(ORIG, model["drops"])
        chk = L.make_races(rows, feats, prep, L.year_mask(rows, "2025-01-01", "2025-12-31"), seq)
        key = _keys(rows).to_numpy()
        gpu_diff = dict(model.get("gpu_ref_maxdiff") or {})
        for seed in model["seeds"]:
            s = _predict_rows(model, seed, chk, prep)
            df = pd.DataFrame({"key": key[s.index.to_numpy()], "score": s.to_numpy()})
            ref_path = _abs(model["ref_2025"][str(seed)])
            if ref_path.exists():
                old = pd.read_parquet(ref_path)
                assert list(old["key"]) == list(df["key"]), "参照と行の順が違う"
                d = float(np.abs(old["score"].to_numpy().astype(np.float64) - df["score"].to_numpy().astype(np.float64)).max())
                print(f"seed {seed}: 既存の参照との |差| {d:.2e}（書き直さない）")
                continue
            gpu = pd.read_parquet(ORIG / "runs" / model_id / f"seed{seed}_global_2025.parquet")
            gk = key  # 元の表の行番号 → キー
            g = pd.Series(gpu["score"].to_numpy(), index=gk[gpu["row"].to_numpy()])
            n = pd.Series(df["score"].to_numpy(), index=df["key"].to_numpy())
            if set(g.index) != set(n.index):
                print(f"seed {seed}: GPU の保存済みと行の組が違う（{len(g)} / {len(n)}）")
                gpu_diff[str(seed)] = None
            else:
                gpu_diff[str(seed)] = float(np.abs(n.to_numpy().astype(np.float64)
                                                   - g.loc[n.index].to_numpy().astype(np.float64)).max())
                print(f"seed {seed}: CPU と GPU の保存済みの |差| 最大 {gpu_diff[str(seed)]:.2e}")
            ref_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(ref_path, index=False)
            model["gpu_ref_maxdiff"] = gpu_diff
            LL._write_json(LL.model_path(LIVE, model_id), model)
    finally:
        L.TABLE = saved
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--make-ref", metavar="MODEL_ID", required=True)
    a = ap.parse_args(argv)
    return make_ref(a.make_ref)


if __name__ == "__main__":
    sys.exit(main())
