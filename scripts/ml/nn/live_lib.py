"""まだ走っていないレースの予測に使う、純粋な関数（対象の判定・検査・選択・表示）。

保存・読み込み・モデルの採用などは別の関数（後続のタスク）がこのファイルに足す。ここでは data/ に書かない。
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
    lines.append(f"- 取消は {result.get('fetched_at', '')} 時点まで反映")
    if not result.get("scratch_verified", False):
        lines.append("- 取消の反映は未確認")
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
