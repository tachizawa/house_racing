"""受け入れ検査（spec §7）の補助。

  live_accept.py blank --src-version 20261209T031513Z --day 2026-12-06 [--dst-version ID]
      その日のレースを「出馬表の状態」に書き換えた版を data/_40y/versions/<dst> に複製する（元の版は触らない）。
  live_accept.py vs-fwd --build DIR --day 2026-12-06 [--model ftp_final]
      build の予測を、前向きの検証の保存済み予測（nn_fwd。読むだけ）と比べる（検査 1）。
  live_accept.py compare --a DIR --b DIR --day 2026-12-06 [--model ftp_final]
      2つの build の同じ日の予測を比べる（検査 3）。違えば特徴量の列ごとの差も出す。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))

RACE_DIR = ROOT / "data/_40y"
LIVE = ROOT / "data/ml/live"
FWD = ROOT / "data/ml/explore/nn_fwd"

# 出馬表の行で空の結果列（docs/ml/live_probe_20261212.md）
EMPTY_HORSE_COLS = ["result_kakutei_jyuni", "result_time_sec", "result_margin_sec", "result_jyuni_1c",
                    "result_jyuni_2c", "result_jyuni_3c", "result_jyuni_4c", "result_last_3f_sec",
                    "result_haron_l4_sec", "result_ba_taijyu_kg", "result_zogen_sa_kg", "result_odds",
                    "result_ninki"]
ZERO_HORSE_COLS = ["result_dochaku_kubun", "result_dochaku_tosu"]
KEEP_IJYO = {"1", "2", "3"}           # 取消・除外（消すと頭数が変わる）
# races.csv: 0 / 空にする列（出馬表の races は syusso_tosu・nyusen_tosu が 0、ラップ・上がりは空、天候・馬場は未確定の 0）
ZERO_RACE_COLS = ["syusso_tosu", "nyusen_tosu", "tenko_cd", "siba_baba_cd", "dirt_baba_cd", "baba_cd"]
EMPTY_RACE_COLS = ["first_3f_sec", "last_3f_sec"]


def _is_day(race_id: str, day8: str) -> bool:
    return race_id.startswith(day8)


def blank_races_csv(src: Path, dst: Path, day8: str) -> dict:
    """races.csv: day8（YYYYMMDD）のレースを出馬表の状態にする。ほかの行・列は変えない。"""
    n = 0
    with src.open("r", encoding="utf-8", newline="") as fin, dst.open("w", encoding="utf-8", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout, lineterminator="\n")
        header = next(reader)
        ix = {c: header.index(c) for c in header}
        writer.writerow(header)
        for row in reader:
            if _is_day(row[ix["race_id"]], day8):
                n += 1
                row[ix["data_kubun"]] = "2"
                for c in ZERO_RACE_COLS:
                    if c in ix:
                        row[ix[c]] = "0"
                for c in EMPTY_RACE_COLS:
                    if c in ix:
                        row[ix[c]] = ""
                if "lap_times_sec" in ix:
                    row[ix["lap_times_sec"]] = re.sub(r"[^;]+", "", row[ix["lap_times_sec"]])
            writer.writerow(row)
    return {"blanked_races": n}


def blank_race_horses_csv(src: Path, dst: Path, day8: str) -> dict:
    """race_horses.csv: day8 の行を出馬表の状態にする（取消・除外 1/2/3 は残し、4/5 は 0 にする）。"""
    n = rows = 0
    with src.open("r", encoding="utf-8", newline="") as fin, dst.open("w", encoding="utf-8", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout, lineterminator="\n")
        header = next(reader)
        ix = {c: header.index(c) for c in header}
        writer.writerow(header)
        for row in reader:
            rows += 1
            if _is_day(row[ix["race_id"]], day8):
                n += 1
                row[ix["data_kubun"]] = "2"
                for c in EMPTY_HORSE_COLS:
                    row[ix[c]] = ""
                for c in ZERO_HORSE_COLS:
                    row[ix[c]] = "0"
                if row[ix["result_ijyo_cd"]] not in KEEP_IJYO:
                    row[ix["result_ijyo_cd"]] = "0"
            writer.writerow(row)
    return {"blanked_rows": n, "rows": rows}


def make_blank_version(src: Path, dst: Path, day8: str) -> dict:
    """版 src を dst に複製し、day8 の結果を消す。manifest の行数・大きさ・sha256・version_id を合わせる。"""
    from live_build import BuildError, _sha256
    if dst.exists():
        raise BuildError(f"{dst} は既にある")
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise BuildError(f"{src} の版は完成していない")
    tmp = dst.with_name(dst.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        stats = {}
        for entry in manifest["files"]:
            name = entry["name"]
            if name == "races.csv":
                stats.update(blank_races_csv(src / name, tmp / name, day8))
            elif name == "race_horses.csv":
                stats.update(blank_race_horses_csv(src / name, tmp / name, day8))
            else:
                shutil.copy2(src / name, tmp / name)
                continue
            entry["bytes"] = (tmp / name).stat().st_size
            entry["sha256"] = _sha256(tmp / name)
        manifest["blank_edit"] = {"source_version": manifest["version_id"], "day": day8, **stats,
                                  "note": "受け入れ検査: その日の結果を消して出馬表の状態にした（取消 1/2/3 は残す）"}
        manifest["version_id"] = dst.name
        (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.rename(dst)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return stats


# ---------------------------------------------------------------------------
# 予測の比較（実データが要る。テストはしない）
# ---------------------------------------------------------------------------
def day_scores(build_dir: Path, day: str, model: dict):
    """build の day の全行を予測する。返す値: (rows の day の行, feats の day の行, 種ごとの点数 Series のリスト)"""
    import pandas as pd
    import live_predict as LP
    import nnlib as L
    saved = L.TABLE
    try:
        rows, feats, meta, prep, seq = LP._prepare(build_dir, model["drops"])
        sanity = LP.sanity_2025(model, rows, feats, meta, prep, seq)
        mask = (pd.to_datetime(rows["race_date"]) == pd.Timestamp(day)).to_numpy()
        fwd = L.make_races(rows, feats, prep, mask, seq)
        ps = []
        for sd in model["seeds"]:
            s = LP._predict_rows(model, sd, fwd, prep)
            ps.append(pd.Series(s.to_numpy(), index=rows.index[s.index.to_numpy()]))
        return rows, feats, ps, sanity
    finally:
        L.TABLE = saved


def _keyed(rows, ps):
    import pandas as pd
    key = rows["race_id"].astype(str) + "_" + rows["umaban"].astype(str)
    return [pd.Series(p.to_numpy(), index=key.loc[p.index].to_numpy()) for p in ps]


def _summ(rows, ps, model):
    import live_lib as LL
    out = LL.pick_races(ps, rows, model["t_main"], model["t_sub"])
    return out


#: 同じ CPU 同士（compare）の数値の許容。
CPU_TOL = 1e-6
#: GPU 由来の参照（nn_fwd）と比べる vs-fwd の数値の上限。GPU と CPU の差（ftp_final の gpu_ref_maxdiff は 1.1〜1.5e-4）は
#: 合否に使わないが、特徴量の経路が壊れたときの大きな差は拾う（spec §7 の受け入れ2）。
VS_FWD_TOL = 1e-3


def _report(name_a, ra, psa, name_b, rb, psb, model, tol: float = CPU_TOL) -> dict:
    """2つの予測を比べる。合否は行・レースの組、段階、上位3頭の一致と、点数・eh_n の |差| ≤ tol。"""
    import numpy as np
    ka, kb = _keyed(ra, psa), _keyed(rb, psb)
    res = {"seeds": {}}
    ok = True
    for sd, a, b in zip(model["seeds"], ka, kb):
        common = a.index.intersection(b.index)
        same_set = set(a.index) == set(b.index)
        d = float(np.abs(a.loc[common].to_numpy(np.float64) - b.loc[common].to_numpy(np.float64)).max()) if len(common) else float("nan")
        res["seeds"][str(sd)] = {"n_a": len(a), "n_b": len(b), "same_keys": same_set, "max_abs_diff": d}
        ok &= same_set and d <= tol
    oa, ob = _summ(ra, psa, model), _summ(rb, psb, model)
    common = oa.index.intersection(ob.index)
    eh = (float(np.abs(oa.loc[common, "eh_n"].to_numpy() - ob.loc[common, "eh_n"].to_numpy()).max())
          if len(common) else float("nan"))   # 共通のレースが無い（比較できない）は不合格
    tier_same = bool((oa.loc[common, "tier"] == ob.loc[common, "tier"]).all())
    picks_same = bool(all(oa.at[r, "picks"] == ob.at[r, "picks"] for r in common))
    res.update({"races_a": len(oa), "races_b": len(ob), "same_races": set(oa.index) == set(ob.index),
                "eh_n_max_abs_diff": eh, "tier_same": tier_same, "picks_same": picks_same,
                "selected_a": int((oa["tier"] != "").sum()), "selected_b": int((ob["tier"] != "").sum())})
    ok &= res["same_races"] and len(common) > 0 and eh <= tol and tier_same and picks_same
    res["tol"] = tol
    res["pass"] = bool(ok)
    return res


def cmd_vs_fwd(a) -> int:
    import pandas as pd
    import live_lib as LL
    model = LL.load_model(LIVE, a.model)
    rows, feats, ps, sanity = day_scores(Path(a.build), a.day, model)
    fr = pd.read_parquet(FWD / "rows.parquet")
    pf = []
    for sd in model["seeds"]:
        df = pd.read_parquet(FWD / "runs" / "fwd_ftp_final" / f"seed{sd}_global_fwd.parquet")
        s = pd.Series(df["score"].to_numpy(), index=df["row"].to_numpy())
        keep = pd.to_datetime(fr.loc[s.index, "race_date"]) == pd.Timestamp(a.day)
        pf.append(s[keep.to_numpy()])
    res = _report("build", rows, ps, "fwd", fr, pf, model, tol=VS_FWD_TOL)   # 参照は GPU。GPU/CPU の差は通す
    res["sanity"] = sanity
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["pass"] else 1


def cmd_compare(a) -> int:
    import numpy as np
    import live_lib as LL
    model = LL.load_model(LIVE, a.model)
    ra, fa, psa, sa = day_scores(Path(a.a), a.day, model)
    rb, fb, psb, sb = day_scores(Path(a.b), a.day, model)
    res = _report("a", ra, psa, "b", rb, psb, model)
    res["sanity_a"], res["sanity_b"] = sa, sb
    if not res["pass"]:
        import pandas as pd
        ka = ra["race_id"].astype(str) + "_" + ra["umaban"].astype(str)
        kb = rb["race_id"].astype(str) + "_" + rb["umaban"].astype(str)
        d = pd.Timestamp(a.day)
        ma = (pd.to_datetime(ra["race_date"]) == d).to_numpy()
        mb = (pd.to_datetime(rb["race_date"]) == d).to_numpy()
        A = fa[ma].set_index(ka[ma].to_numpy())
        B = fb[mb].set_index(kb[mb].to_numpy())
        idx = A.index.intersection(B.index)
        diffs = {}
        for c in A.columns.intersection(B.columns):
            x, y = A.loc[idx, c], B.loc[idx, c]
            if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                bad = ~((x == y) | (x.isna() & y.isna()))
                if bad.any():
                    diffs[c] = {"rows": int(bad.sum()), "max_abs": float(np.nanmax(np.abs(x[bad].to_numpy(np.float64) - y[bad].to_numpy(np.float64)))) if (x[bad].notna() & y[bad].notna()).any() else None}
            else:
                bad = ~((x.astype(str) == y.astype(str)))
                if bad.any():
                    diffs[c] = {"rows": int(bad.sum())}
        res["feature_diff_columns"] = diffs
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["pass"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("blank")
    b.add_argument("--src-version", required=True)
    b.add_argument("--day", required=True)
    b.add_argument("--dst-version", default=None)
    v = sub.add_parser("vs-fwd")
    v.add_argument("--build", required=True)
    v.add_argument("--day", required=True)
    v.add_argument("--model", default="ftp_final")
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--day", required=True)
    c.add_argument("--model", default="ftp_final")
    a = ap.parse_args(argv)
    if a.cmd == "blank":
        day8 = a.day.replace("-", "")
        dst = a.dst_version or f"{a.src_version}_blank{day8[4:]}"
        stats = make_blank_version(RACE_DIR / "versions" / a.src_version, RACE_DIR / "versions" / dst, day8)
        print(f"完成: {dst} {stats}")
        return 0
    return cmd_vs_fwd(a) if a.cmd == "vs-fwd" else cmd_compare(a)


if __name__ == "__main__":
    raise SystemExit(main())
