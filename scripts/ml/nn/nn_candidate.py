"""採用中のモデルから候補モデルをファインチューニングし、比較期間で採用中と比べる（spec §6）。

  python scripts/ml/nn/nn_candidate.py --build data/ml/live/builds/<build_id> [--holdout-weeks 12] [--smoke]

- 学習: 2025-01-01〜d（d = 結果のある最後の日 − H 週）。比較期間 d+1〜最後の日は学習にも閾値にも使わない。
  エポック数は固定（run_ft.FT）。ES は無い。
- 閾値: 比較期間の全レースの eh_n（予測だけ）から、採用中と同じ件数を選ぶ分位で決める。結果は読まない。
- 出力: data/ml/live/models/<id>/（seed<k>.pt・ref2025_seed<k>.parquet・model.json）と
        data/ml/live/candidates/<id>/report.md・comparison.json
- 採用はしない。採用は `nn_model.py adopt <id> --reason ...`（所有者が手で）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_lib as LL  # noqa: E402
import live_predict as LP  # noqa: E402
import nnlib as L  # noqa: E402
import select_rule as SR  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
LIVE = ROOT / "data/ml/live"


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _scores(model: dict, rows, batch, prep) -> list[pd.Series]:
    """種ごとの点数（CPU）。index = rows の行ラベル。"""
    out = []
    for sd in model["seeds"]:
        s = LP._predict_rows(model, sd, batch, prep)
        out.append(pd.Series(s.to_numpy(), index=rows.index[s.index.to_numpy()]))
    return out


def _summ(df: pd.DataFrame, t: float) -> dict:
    s = df[df["eh_n"] >= t]
    n = len(s)
    lo, hi = SR.boot_day(s) if n else (float("nan"),) * 2
    res = {"t": float(t), "n": int(n), "share": n / len(df) if len(df) else float("nan"),
           "hits": float(s["hits"].mean()) if n else float("nan"), "ci": [float(lo), float(hi)]}
    if n:
        fb = SR.fs_baseline(df, n)
        dlo, dhi = SR.boot_rule_vs_fs(df, t)
        res.update(fs_baseline=float(fb), diff_vs_fs=res["hits"] - float(fb), diff_ci=[float(dlo), float(dhi)])
    return res


def _fmt(x: dict) -> str:
    if not x["n"]:
        return f"T={x['t']:.4f}: 選択なし"
    return (f"T={x['t']:.4f}: {x['n']} レース（{x['share']:.1%}）、的中 {x['hits']:.3f} 頭 "
            f"[{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]、同数の頭数順 {x['fs_baseline']:.3f}、"
            f"差 {x['diff_vs_fs']:+.3f} [{x['diff_ci'][0]:+.3f}, {x['diff_ci'][1]:+.3f}]")


def render_report(cid: str, info: dict, cmp_: dict) -> str:
    a, c = cmp_["active"], cmp_["candidate"]
    p = info["periods"]
    lines = [
        f"# 候補モデル {cid} の比較", "",
        f"- 作成: {info['created_at']}" + ("（smoke: 種1本・1エポック。採用を想定しない）" if info["smoke"] else ""),
        f"- 基にしたモデル（採用中）: {info['base']}（種 {info['active_seeds']}）、候補の種 {info['seeds']}",
        f"- ビルド: {info['build']}（重複除去 {info['dedupe']}）",
        f"- 学習期間: {p['train'][0]}〜{p['train'][1]}（{info['n_train_races']} レース。固定 {info['epochs']} エポック・"
        f"lr {info['lr']}・bs {info['bs']}、ES なし）",
        f"- 比較期間: {p['compare'][0]}〜{p['compare'][1]}（結果のある全 {cmp_['n_races']} レース。学習・閾値に不使用）",
        "", "## 比較期間の全レース", "",
        "| モデル | 平均的中（頭） | 区間（開催日単位 95%） |", "|---|---|---|",
        f"| 採用中 {info['base']} | {a['all_hits']:.3f} | [{a['all_ci'][0]:.3f}, {a['all_ci'][1]:.3f}] |",
        f"| 候補 {cid} | {c['all_hits']:.3f} | [{c['all_ci'][0]:.3f}, {c['all_ci'][1]:.3f}] |",
        "", "## 選んだレース", "",
        "候補の T は比較期間の全レースの eh_n の分位で決めた（採用中と同じ件数を選ぶ。結果は見ていない）。", "",
        f"- 主 採用中: {_fmt(a['main'])}", f"- 主 候補: {_fmt(c['main'])}",
        f"- 副 採用中: {_fmt(a['sub'])}", f"- 副 候補: {_fmt(c['sub'])}",
        "", "## 注記", "",
        "- 比較期間のレース数は少なく、区間が広い。差は確認できないことが多い。",
        f"- 採用は `nn_model.py adopt {cid} --reason ...` で手動。自動では採用しない。",
    ]
    if info["smoke"]:
        lines.append("- smoke の候補は note に smoke を含み、`adopt` は `--force` が無ければ拒む。")
    return "\n".join(lines) + "\n"


def verify_candidate(live: Path, cid: str, sanity_fn) -> dict:
    """model.json を load_model で読み直し（nn_picks と同じ経路）、健全性 2025 を実行して結果を model.json と
    report.md に記録する。失敗（CheckFailed）なら status=sanity_failed を書いて SystemExit(1)。"""
    cand = LL.load_model(live, cid)
    rpt = live / "candidates" / cid / "report.md"
    try:
        res = sanity_fn(cand)
    except LP.CheckFailed as e:
        cand["status"] = "sanity_failed"
        cand["sanity_2025"] = {"ok": False, "error": str(e)}
        cand["note"] = "健全性 2025 に失敗（使えない候補）。" + str(cand.get("note") or "")
        LL._write_json(LL.model_path(live, cid), cand)
        if rpt.exists():
            rpt.write_text(rpt.read_text(encoding="utf-8")
                           + f"\n## 健全性 2025\n\n失敗（使えない候補）: {e}\n", encoding="utf-8")
        print(f"健全性 2025 失敗: {e}", file=sys.stderr)
        raise SystemExit(1)
    cand["sanity_2025"] = {"ok": True, "per_seed": res}
    LL._write_json(LL.model_path(live, cid), cand)
    if rpt.exists():
        lines = "".join(f"- seed {k}: {v['rows']} 行、|差| 最大 {v['max_abs_diff']:.2e}\n" for k, v in res.items())
        rpt.write_text(rpt.read_text(encoding="utf-8") + "\n## 健全性 2025\n\n" + lines
                       + "（保存した参照と全行一致。|差| = 0）\n", encoding="utf-8")
    return res


def build_mismatch(bj: dict, active: dict) -> str | None:
    """build と採用中のモデルの調教の重複除去が違う理由。同じなら None（nn_picks と同じく、キーが無いモデルは除く）。
    違うと比較期間（重複のある 2026-11 以降を含む）の採用中モデルの入力がずれ、比べられない。"""
    want = bool(active.get("dedupe", True))
    if bool(bj.get("dedupe")) != want:
        return f"build の重複除去 {bj.get('dedupe')!r} が採用中 {active.get('id')} の {want!r} と違う"
    return None


def precheck_active(active: dict, sanity_fn) -> dict:
    """採用中のモデルの健全性 2025 を、候補を作る build で確かめる。通らなければ SystemExit（何も書かない）。"""
    try:
        return sanity_fn(active)
    except LP.CheckFailed as e:
        raise SystemExit(f"候補を作らない: 採用中 {active['id']} の健全性 2025 がこの build で通らない: {e}")


def run(build_dir: Path, holdout_weeks: int, smoke: bool, live: Path = LIVE) -> str:
    import torch
    import run_ft

    bj = json.loads((build_dir / "build.json").read_text(encoding="utf-8"))
    if bj.get("status") != "complete":
        raise SystemExit(f"build {build_dir} は完成していない（status={bj.get('status')}）")
    active = LL.active_model(live)
    why = build_mismatch(bj, active)
    if why:
        raise SystemExit(f"候補を作らない: {why}")
    drops = list(active["drops"])
    saved_tbl = L.TABLE
    saved_ft = dict(run_ft.FT)
    try:
        rows, feats, meta, prep, seq = LP._prepare(build_dir, drops)
        has = rows["has_result"].astype(bool)
        last_day = rows.loc[has, "race_date"].max().strftime("%Y-%m-%d")
        per = LL.candidate_periods(last_day, holdout_weeks)
        try:
            LL.check_compare_after_fit(active, per)
        except ValueError as e:
            raise SystemExit(f"候補を作らない: {e}")
        cid = "ft_" + per["train"][1].replace("-", "") + ("_smoke" if smoke else "")
        mdir = live / "models" / cid
        if LL.model_path(live, cid).exists():
            raise SystemExit(f"{cid} は既にある（{mdir}）。上書きしない"
                             "（健全性の記録が無い途中の候補なら、所有者の了解を得てフォルダを消してから作り直す）")
        # 採用中のモデルがこの表で保存どおりの点数を出すこと（比べる相手の入力がずれていないこと）
        precheck_active(active, lambda m: LP.sanity_2025(m, rows, feats, meta, prep, seq))
        cdir = live / "candidates" / cid
        print(f"最後の結果の日 {last_day}、学習 {per['train']}、比較 {per['compare']}、候補 {cid}", flush=True)

        tr = L.make_races(rows, feats, prep, L.year_mask(rows, *per["train"]), seq)
        cmpb = L.make_races(rows, feats, prep, L.year_mask(rows, *per["compare"]), seq)
        if not len(tr.mask) or not len(cmpb.mask):
            raise SystemExit("学習または比較のレースが無い")
        print(f"学習 {len(tr.mask)} レース / 比較 {len(cmpb.mask)} レース", flush=True)

        seeds = list(active["seeds"])[:1] if smoke else list(active["seeds"])
        if smoke:
            run_ft.FT["epochs"] = 1
        cfg = L.TrainCfg(**run_ft.CFG)
        mdir.mkdir(parents=True, exist_ok=True)
        weights = {}
        for sd in seeds:
            while True:
                L.wait_until_gpu_free(print)
                dev = torch.device("cuda" if torch.cuda.is_available() and not L.gpu_blocked() else "cpu")
                try:
                    net = L.RaceModel(prep.n_num, prep.cat_sizes, cfg.d, cfg.layers, cfg.heads, cfg.dropout,
                                      attn=cfg.attn, seq_dim=tr.seq.shape[-1], seq_k=tr.seq.shape[-2],
                                      ds=cfg.ds, seq_layers=cfg.seq_layers).to(dev)
                    net.load_state_dict(torch.load(LP._abs(active["weights"][str(sd)]), map_location=dev))
                    torch.manual_seed(sd)
                    t0 = time.time()
                    ftm = run_ft.finetune(net, tr, "pl+bce", sd, dev, print)
                    break
                except L.Interrupted:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            path = mdir / f"seed{sd}.pt"
            torch.save({k: v.cpu() for k, v in ftm.state_dict().items()}, path)
            weights[str(sd)] = _rel(path)
            print(f"seed {sd}: {dev} {time.time() - t0:.0f}s → {path.name}", flush=True)
            del net, ftm

        cand = {"id": cid, "seeds": seeds, "weights": weights,
                "ref_2025": {str(sd): _rel(mdir / f"ref2025_seed{sd}.parquet") for sd in seeds},
                "drops": drops, "dedupe": bj.get("dedupe"), "t_main": None, "t_sub": None,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "base": active["id"], "fit_range": list(per["train"]),
                "note": ("smoke（種1本・1エポック。採用しない）" if smoke else "")
                        + f"ファインチューニング: 学習 {per['train'][0]}〜{per['train'][1]} / 比較 "
                          f"{per['compare'][0]}〜{per['compare'][1]}（不使用）"}

        # 比較期間の予測（CPU）。T は予測だけから決める
        ps_a = _scores(active, rows, cmpb, prep)
        ps_c = _scores(cand, rows, cmpb, prep)
        df_a = LL.pick_races(ps_a, rows, active["t_main"], active["t_sub"])
        df_c0 = LL.pick_races(ps_c, rows, 0.0, 0.0)
        t_main, t_sub = LL.candidate_thresholds(df_a, active["t_main"], active["t_sub"], df_c0)
        cand["t_main"], cand["t_sub"] = t_main, t_sub

        # 候補自身の 2025 の参照（CPU、この表で）
        chk = L.make_races(rows, feats, prep, L.year_mask(rows, "2025-01-01", "2025-12-31"), seq)
        key = LP._keys(rows).to_numpy()
        for sd in seeds:
            s = LP._predict_rows(cand, sd, chk, prep)
            pd.DataFrame({"key": key[s.index.to_numpy()], "score": s.to_numpy()}).to_parquet(
                LP._abs(cand["ref_2025"][str(sd)]), index=False)

        cmp_ = {"n_races": int(len(df_a)),
                "active": {"main": _summ(df_a, active["t_main"]), "sub": _summ(df_a, active["t_sub"]),
                           "all_hits": float(df_a["hits"].mean()), "all_ci": [float(x) for x in SR.boot_day(df_a)]},
                "candidate": {"main": _summ(df_c0, t_main), "sub": _summ(df_c0, t_sub),
                              "all_hits": float(df_c0["hits"].mean()),
                              "all_ci": [float(x) for x in SR.boot_day(df_c0)]}}
        info = {"created_at": cand["created_at"], "smoke": smoke, "base": active["id"],
                "active_seeds": active["seeds"], "seeds": seeds, "build": build_dir.name, "dedupe": bj.get("dedupe"),
                "periods": per, "n_train_races": int(len(tr.mask)), "epochs": run_ft.FT["epochs"],
                "lr": run_ft.FT["lr"], "bs": run_ft.FT["bs"]}
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "comparison.json").write_text(json.dumps({"info": info, "comparison": cmp_}, ensure_ascii=False,
                                                         indent=2), encoding="utf-8")
        (cdir / "report.md").write_text(render_report(cid, info, cmp_), encoding="utf-8")
        LL._write_json(LL.model_path(live, cid), cand)   # 最後に書く（途中で落ちた候補は一覧に出ない）
        verify_candidate(live, cid, lambda m: LP.sanity_2025(m, rows, feats, meta, prep, seq))
        print(f"候補 {cid}: T 主 {t_main:.4f} 副 {t_sub:.4f}（採用中 {active['t_main']:.4f} / {active['t_sub']:.4f}）")
        print(f"report: {cdir / 'report.md'}")
        return cid
    finally:
        L.TABLE = saved_tbl
        run_ft.FT.clear()
        run_ft.FT.update(saved_ft)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--holdout-weeks", type=int, default=12)
    ap.add_argument("--smoke", action="store_true", help="種1本・1エポックで一通り動かす（note に smoke）")
    a = ap.parse_args(argv)
    run(LP._abs(str(a.build)), a.holdout_weeks, a.smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())
