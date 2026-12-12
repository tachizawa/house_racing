"""まだ走っていないレースの予測に使う関数。

- 純粋な関数（対象の判定・検査・選択・表示・候補の期間と T）は data/ を読み書きしない。
- 保存と読み込み（`save` / `load_latest` / `latest_markdown`）、モデルの記録と採用（`active_model` / `adopt` /
  `rollback` / `load_model` / `list_models` / `_write_json`）は、引数の root（既定 data/ml/live）の下を読み書きする。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
import select_rule as SR  # noqa: E402
from keiba.config import JYO_CD_TO_NAME  # noqa: E402

# wf_chain_preday.ps1 の $drop（前日条件で外す16列）の写し。テストで ps1 の文字列と一致を確かめる
PREDAY_DROP = [
    "c_weight", "c_zogen", "x_weight_vs_mean", "baba_cd",
    "st_S_ae_top3_going", "st_S_log_n_going", "st_D_ae_top3_going", "st_D_log_n_going",
    "st_DS_ae_top3_going", "st_DS_log_n_going", "st_SS_ae_top3_going", "st_SS_log_n_going",
    "stx_S_ae_sdg", "stx_DS_ae_sdg", "rel_stx_S_ae_sdg_diff", "rel_stx_S_ae_sdg_pct",
]


def _day_rows(rows: pd.DataFrame, day: str) -> pd.DataFrame:
    return rows[pd.to_datetime(rows["race_date"]) == pd.Timestamp(day)]


def target_mask(rows: pd.DataFrame, day: str, races_on_day: int | None = None) -> tuple[np.ndarray, dict]:
    """予測の対象の行（その日で、どの行にも結果が無いレース）の mask と、レース数の内訳。

    races_on_day: live の版の races.csv にあるその日の平地のレース数。データセットに行が無いレース
    （馬番 "00" だけだったレース）は races_not_final に数える。省くと 0。
    """
    d = _day_rows(rows, day)
    has = d.groupby("race_id")["has_result"].any()
    done = set(has.index[has])
    todo = set(has.index[~has])
    mask = (rows["race_id"].isin(todo) & rows.index.isin(d.index)).to_numpy()
    total = len(has)
    return mask, {
        "races_total": total,
        "races_target": len(todo),
        "races_with_result": len(done),
        "races_not_final": max(0, int(races_on_day) - total) if races_on_day is not None else 0,
    }


def all_done_mask(rows: pd.DataFrame, day: str) -> np.ndarray:
    """対象日の全レースに結果がある日の mask（過去の日付用）。結果の無い行が1つでもあれば全部 False。"""
    d = _day_rows(rows, day)
    if len(d) == 0 or not d["has_result"].all():
        return np.zeros(len(rows), dtype=bool)
    return rows.index.isin(d.index)


def suspicious_missing(feats: pd.DataFrame, target: np.ndarray, ref: np.ndarray, cols: list[str]) -> list[str]:
    """対象の行で全部欠損なのに、ref の行では欠損が 99% 未満の列（ref では普通に入っている列が空）。"""
    out = []
    for c in cols:
        if not feats.loc[target, c].isna().all():
            continue
        if feats.loc[ref, c].isna().mean() < 0.99:
            out.append(c)
    return out


def pick_races(ps: list[pd.Series], rows: pd.DataFrame, t_main: float, t_sub: float,
               rank_by: str | None = None) -> pd.DataFrame:
    """全レースの eh_n・上位3頭の馬番と qn・tier（"★★": ≥ t_sub、"★": ≥ t_main、""）。

    上位3頭の並びは select_rule.eh_from_scores のものをそのまま使う。qn は同じ式で出す（eh_n の内訳）。
    """
    out = SR.eh_from_scores(ps, rows, rank_by=rank_by).copy()
    idx = ps[0].index
    r = rows.loc[idx]
    rid = r["race_id"].to_numpy()
    q = sum(1 / (1 + np.exp(-(p + np.log(3 / 11)))) for p in ps) / len(ps)
    df = pd.DataFrame({"race": rid, "u": r["umaban"].astype(str).to_numpy(), "q": q.to_numpy()})
    df["qn"] = df["q"] * 3 / df.groupby("race")["q"].transform("sum")
    lookup = {(a, b): v for a, b, v in zip(df["race"], df["u"], df["qn"])}
    out["picks_qn"] = [[float(lookup[(rid_, u)]) for u in us] for rid_, us in zip(out.index, out["picks"])]
    out["tier"] = np.where(out["eh_n"] >= t_sub, "★★", np.where(out["eh_n"] >= t_main, "★", ""))
    return out


def match_rate_threshold(eh_ref: pd.Series, t_ref: float, eh_cand: pd.Series) -> float:
    """ref で ≥ t_ref が k 件のとき、cand で同じ割合・件数を選ぶ閾値（降順 k 番目）。

    同値は select_rule.choose_t と同じく組ごと含める（k 番目と同じ値は全部選ぶので、閾値はその値）。
    """
    k = int((eh_ref >= t_ref).sum())
    if k == 0:
        return float("inf")
    c = np.sort(eh_cand.to_numpy(dtype=float))[::-1]
    return float(c[min(k, len(c)) - 1])


def _venue(jyo) -> str:
    return JYO_CD_TO_NAME.get(str(jyo).zfill(2), str(jyo))


def render(result: dict) -> str:
    """予測の結果（dict）を日本語の Markdown にする。"""
    st = result.get("status")
    lines = [f"# {result.get('date', '')} の予想（NN の選択規則）", ""]
    ver = result.get("versions") or {}
    lines.append(f"- モデル: {result.get('model_id', '')}")
    lines.append(f"- 閾値 T: {result.get('t_main')}（★★: {result.get('t_sub')}）")
    if ver:
        lines.append("- データ版: " + "、".join(f"{k} {v}" for k, v in ver.items()))
    if result.get("scratch_verified", False):
        lines.append(f"- 取消は {result.get('fetched_at', '')} 時点まで反映")
    else:
        lines.append(f"- 取消の反映は未確認（取り込み {result.get('fetched_at', '')}）")
    if result.get("scratches_not_found"):
        lines.append(f"- 出馬表の馬に当たらなかった取消・除外: {result['scratches_not_found']}")
    lines.append("")
    if st == "no_races":
        lines.append("開催なし")
        return "\n".join(lines) + "\n"
    if st == "not_final":
        lines.append("出馬表が未確定（枠順の発表後に依頼してください）")
        return "\n".join(lines) + "\n"
    lines.append(f"対象 {result.get('races_target', 0)} レース / 平地 {result.get('races_total', 0)} レース"
                 f"（未確定 {result.get('races_not_final', 0)}）")
    if result.get("races_with_result", 0) > 0:
        lines.append(f"結果の出ているレース {result['races_with_result']} 件は対象外")
    lines.append("")
    picks = result.get("picks") or []
    if not picks:
        lines.append("該当なし")
        return "\n".join(lines) + "\n"
    lines += ["| 印 | eh_n | レース | 上位3頭（馬番 馬名 qn） |", "|---|---|---|---|"]
    for p in picks:
        race = (f"{_venue(p.get('jyo'))}{p.get('race_num')}R {p.get('race_name') or ''} "
                f"{p.get('track_kind', '')}{p.get('kyori_m', '')}m {p.get('field_size', '')}頭").replace("  ", " ")
        hs = " / ".join(f"{h['umaban']} {h.get('bamei') or ''} {h['qn']:.2f}".replace("  ", " ") for h in p["horses"])
        lines.append(f"| {p['tier']} | {p['eh_n']:.2f} | {race} | {hs} |")
    hits = result.get("hits")
    if hits is not None:
        lines += ["", f"的中: {hits}"]
    return "\n".join(lines) + "\n"


# ---- モデルの採用・戻し (Task 7) ----
import json as _json  # noqa: E402
import os as _os  # noqa: E402
from datetime import datetime as _dt, timezone as _tz  # noqa: E402

_DEFAULT_ID = "ftp_final"


def _default_root() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "ml" / "live"


def _now() -> str:
    return _dt.now(_tz.utc).isoformat(timespec="seconds")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    _os.replace(tmp, path)


def _write_json(path: Path, obj: dict) -> None:
    _atomic_write(path, _json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def model_path(root: Path, model_id: str) -> Path:
    return Path(root) / "models" / model_id / "model.json"


def load_model(root: Path, model_id: str) -> dict:
    p = model_path(root, model_id)
    if not p.exists():
        raise ValueError(f"モデル {model_id!r} の記録が無い: {p}")
    return _json.loads(p.read_text(encoding="utf-8"))


def list_models(root: Path = None) -> list[str]:
    root = Path(root) if root is not None else _default_root()
    d = root / "models"
    return sorted(p.parent.name for p in d.glob("*/model.json")) if d.exists() else []


def _active_id(root: Path) -> str | None:
    p = root / "active.json"
    return _json.loads(p.read_text(encoding="utf-8"))["id"] if p.exists() else None


def active_model(root: Path = None, default: dict | None = None) -> dict:
    """採用中のモデルの model.json。active.json が無ければ default（既定 ftp_final の雛形）を書いて採用する。
    default は data/ を読まずに済ませたいテスト用の差し込み口。"""
    root = Path(root) if root is not None else _default_root()
    cur = _active_id(root)
    if cur is None:
        if default is None:
            raise ValueError("active.json が無く、既定のモデルの雛形も渡されていない")
        rec = dict(default)
        if not model_path(root, rec["id"]).exists():
            _write_json(model_path(root, rec["id"]), rec)
        _write_json(root / "active.json", {"id": rec["id"], "adopted_at": _now(), "reason": "initial default"})
        return load_model(root, rec["id"])
    return load_model(root, cur)


def adopt(root: Path, model_id: str, reason: str, force: bool = False) -> None:
    """model_id を採用する。history.jsonl に1行足し、active.json を書き換える。
    未知の id は ValueError。note に "smoke" を含むモデルは force=True でないと拒む。
    候補（base のあるモデル）は健全性 2025 に通った記録（sanity_2025.ok が True）が無ければ、force でも拒む
    （作成の途中で落ちた・検査の前に止まった候補を採用しない）。"""
    root = Path(root)
    m = load_model(root, model_id)
    if "smoke" in str(m.get("note") or "") and not force:
        raise ValueError(f"モデル {model_id!r} は smoke 用（note に smoke）。採用するなら force=True / --force")
    if m.get("status") == "sanity_failed":
        raise ValueError(f"モデル {model_id!r} は健全性 2025 に失敗した候補。採用できない")
    if m.get("base") is not None and (m.get("sanity_2025") or {}).get("ok") is not True:
        raise ValueError(f"モデル {model_id!r} は健全性 2025 を通った記録が無い候補。採用できない")
    prev = _active_id(root)
    at = _now()
    hist = root / "history.jsonl"
    hist.parent.mkdir(parents=True, exist_ok=True)
    with hist.open("a", encoding="utf-8") as f:
        f.write(_json.dumps({"at": at, "from": prev, "to": model_id, "reason": reason}, ensure_ascii=False) + "\n")
    _write_json(root / "active.json", {"id": model_id, "adopted_at": at, "reason": reason})


def rollback(root: Path, force: bool = False) -> str:
    """直前の採用の `from` に戻す（= adopt(その id, reason="rollback")）。戻した id を返す。
    履歴が無い・戻り先が無いときは ValueError。戻したこと自体も履歴に残るので、続けて rollback すると行き来する。
    戻り先が smoke のモデルなら adopt と同じく force=True が要る（smoke から本番のモデルに戻った後の rollback で
    smoke に戻らないように）。"""
    root = Path(root)
    hist = root / "history.jsonl"
    lines = [ln for ln in hist.read_text(encoding="utf-8").splitlines() if ln.strip()] if hist.exists() else []
    if not lines:
        raise ValueError("履歴が無いので戻せない")
    prev = _json.loads(lines[-1]).get("from")
    if not prev:
        raise ValueError("戻り先のモデルが履歴に無い")
    adopt(root, prev, reason="rollback", force=force)
    return prev


# ---- 予想の保存と再利用 (Task 6) ----
def _day_dir(root: Path, day: str) -> Path:
    return Path(root) / day.replace("-", "")


def save(root: Path, result: dict) -> Path:
    """root/<YYYYMMDD>/<created_at>.json と .md を書き、latest（ファイル名の基）を更新する。古いものは残す。
    書いた .json のパスを返す。"""
    d = _day_dir(root, result["date"])
    stem = result["created_at"]
    _write_json(d / f"{stem}.json", result)
    _atomic_write(d / f"{stem}.md", render(result))
    _atomic_write(d / "latest", stem)
    return d / f"{stem}.json"


def load_latest(root: Path, day: str) -> dict | None:
    d = _day_dir(root, day)
    p = d / "latest"
    if not p.exists():
        return None
    j = d / f"{p.read_text(encoding='utf-8').strip()}.json"
    return _json.loads(j.read_text(encoding="utf-8")) if j.exists() else None


def latest_markdown(root: Path, day: str) -> str | None:
    d = _day_dir(root, day)
    p = d / "latest"
    if not p.exists():
        return None
    m = d / f"{p.read_text(encoding='utf-8').strip()}.md"
    return m.read_text(encoding="utf-8") if m.exists() else None


# ---- 候補モデル (Task 9) ----
def candidate_periods(last_result_day: str, holdout_weeks: int = 12) -> dict:
    """候補の学習期間と比較期間。d = last_result_day − holdout_weeks 週。
    train = (2025-01-01, d)、compare = (d+1, last_result_day)。重ならない。"""
    last = pd.Timestamp(last_result_day)
    d = last - pd.Timedelta(weeks=holdout_weeks)
    if d < pd.Timestamp("2025-01-01") or holdout_weeks < 1:
        raise ValueError(f"学習期間が空になる（結果のある最後の日 {last_result_day}、保留 {holdout_weeks} 週）")
    f = lambda t: t.strftime("%Y-%m-%d")  # noqa: E731
    return {"train": ("2025-01-01", f(d)), "compare": (f(d + pd.Timedelta(days=1)), f(last))}


#: fit_range が null のモデル（ftp_final）の、結果を学習に使った最後の日。ftp_final は 2014〜2023 で学習し、
#: 2024 年で早期終了（ES）した。ES も結果を使うので 2024 年末までを「使った」とみなす。
FIT_END_WHEN_UNRECORDED = "2024-12-31"


def check_compare_after_fit(active: dict, periods: dict) -> str:
    """候補の比較期間が、基にするモデル（採用中）の結果を使った期間より後にあることを確かめる。
    重なると、比較期間の結果で学習した重みから候補を作り、採用中の側の比較も標本内になる。
    重なれば ValueError。使った最後の日を返す。"""
    fr = active.get("fit_range")
    end = fr[1] if fr else FIT_END_WHEN_UNRECORDED
    if pd.Timestamp(periods["compare"][0]) <= pd.Timestamp(end):
        raise ValueError(f"比較期間の始まり {periods['compare'][0]} が、基にするモデル {active.get('id')} の"
                         f"学習の終わり {end} 以前。比較期間の結果を学習に使ったモデルから候補を作ることになる"
                         "（--holdout-weeks を小さくするか、新しい build を使う）")
    return end


def candidate_thresholds(act: pd.DataFrame, t_main: float, t_sub: float, cand: pd.DataFrame) -> tuple[float, float]:
    """比較期間の全レースの eh_n（予測だけ。結果は読まない）から、候補の (T 主, T 副) を決める。
    採用中のモデルが主・副の T で選ぶ件数と同じ件数を、候補が選ぶ。"""
    ea, ec = act["eh_n"], cand["eh_n"]
    return match_rate_threshold(ea, t_main, ec), match_rate_threshold(ea, t_sub, ec)
