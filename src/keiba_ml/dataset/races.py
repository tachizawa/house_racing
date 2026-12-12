"""既存のデータ版（races.csv / race_horses.csv）から、学習用の出走表を作る。

既存モデルの ``keiba.data.repository`` は「1レースを as_of 付きで引く」ための層で、
数十万行を一括で扱う用途には向かない。ここでは同じ規則（data_kubun の優先順位・
異常区分の扱い）を**表全体に一度に**当てる。規則の定数は ``keiba.config`` のものを
そのまま使い、二重定義しない。

出力は1行 = 1頭 × 1レース。結果の列は ``target_`` / ``result_`` 接頭辞を付け、
特徴量の列と名前で区別できるようにする（integrity.check_feature_columns が検査）。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from keiba import config as keiba_config
from keiba.ingest.store import current_version, read_manifest, version_dir
from keiba_ml.config import CodeConfig, DataConfig
from keiba_ml.dataset import codes

_RACE_USECOLS = (
    "race_id", "hasso_at", "jyo_cd", "kyori_m", "track_cd", "baba_cd",
    "grade_cd", "jyoken_cd_youngest", "syusso_tosu", "data_kubun", "make_date",
)
_RUNNER_USECOLS = (
    "race_id", "umaban", "ketto_num", "bamei", "sex_cd", "barei",
    "result_ijyo_cd", "result_kakutei_jyuni", "result_margin_sec", "result_ba_taijyu_kg",
    "data_kubun", "make_date",
)

#: あれば読む列（schema 4。総合モデル combined が使う）。無い版・合成データでは空文字で埋める。
#: 締切前に分かるもの: 枠・斤量・騎手・調教師・所属・ブリンカー・馬体重の増減（発走の約1時間前）。
#: 結果: 走破タイム・4角の位置・上がり3F（過去走としてだけ使う）。
_RUNNER_OPTIONAL = (
    "wakuban", "futan_kg", "kisyu_code", "chokyosi_code", "tozai_cd", "blinker",
    "result_zogen_sa_kg", "result_time_sec", "result_jyuni_4c", "result_last_3f_sec",
)
#: 出走表に残す名前（元の列名 → データセットの列名）。結果は result_ 接頭辞のまま
#: （特徴量の列名の検査で弾かれる。特徴量にするのは過去走として集計した値だけ）。
_RUNNER_OPTIONAL_RENAME = {"result_zogen_sa_kg": "weight_change_kg"}

#: 馬体重として成り立つ範囲（kg）。JV-Data は計不を 999、取消を 000 で入れる。
WEIGHT_RANGE_KG = (300, 700)

_RESULT_KUBUN = keiba_config.DATA_KUBUN_RESULT_PRIORITY
_PRIORITY = keiba_config.DATA_KUBUN_RESULT_PRIORITY + keiba_config.DATA_KUBUN_ENTRY_PRIORITY


def resolve_race_versions(data_dir: Path, versions: Sequence[str]) -> list[str]:
    if versions:
        return list(versions)
    current = current_version(data_dir)
    if current is None:
        raise FileNotFoundError(
            f"{data_dir} にデータ版がありません。scripts/update_data.py を先に実行してください。")
    return [current]


def _read(path: Path, usecols: Sequence[str], optional: Sequence[str] = ()) -> pd.DataFrame:
    header = pd.read_csv(path, dtype=str, nrows=0).columns
    missing = [c for c in usecols if c not in header]
    if missing:
        raise ValueError(f"{path} に必要な列がありません: {missing}")
    present = [c for c in optional if c in header]
    frame = pd.read_csv(path, dtype=str, na_filter=False, usecols=[*usecols, *present])
    for col in optional:
        if col not in frame:
            frame[col] = ""
    return frame


def load_raw(data_dir: Path, versions: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """指定した版の races / race_horses を縦に連結する（重複はまだ残る）。

    読む版の fromdate のうち最も古い日より前のレースは捨てる。セットアップ取得
    （option 4）には 1954〜1985年などの訂正再配信がまばらに混じり（40年版で156レース）、
    残すと「データは1954年からある」ことになって学習期間の truncated の判定が狂う。

    fromdate は JV-Link の「提供日」でレースの日付ではないので、版ごとに切らない。
    option 1 の差分の版には、それより前の日付のレースの訂正が正当に入っていて、
    古い版と重ねたときに新しい値を勝たせる必要がある。どの版も覆っていない日付だけを
    捨てる。fromdate の無い版が1つでもあれば、覆う範囲が分からないので捨てない。
    捨てたレース数と境の日は attrs["dropped_before_fromdate"] に残す。
    """
    races, runners, fromdates = [], [], []
    for version_id in versions:
        path = version_dir(data_dir, version_id)
        manifest = read_manifest(path)   # 未完成・壊れた版は DataVersionError で止める
        races.append(_read(path / "races.csv", _RACE_USECOLS))
        runners.append(_read(path / "race_horses.csv", _RUNNER_USECOLS, _RUNNER_OPTIONAL))
        fromdate = str(manifest.get("fromdate") or "")[:8]
        fromdates.append(fromdate if len(fromdate) == 8 and fromdate.isdigit() else None)
    races_all = pd.concat(races, ignore_index=True)
    runners_all = pd.concat(runners, ignore_index=True)
    dropped: dict = {"cutoff": None, "races": 0}
    if fromdates and None not in fromdates:
        cutoff = min(fromdates)
        keep = races_all["race_id"].str[:8] >= cutoff
        dropped = {"cutoff": cutoff, "races": int(races_all.loc[~keep, "race_id"].nunique())}
        races_all = races_all[keep]
        runners_all = runners_all[runners_all["race_id"].str[:8] >= cutoff]
    races_all.attrs["dropped_before_fromdate"] = dropped
    return races_all, runners_all


def pick_by_data_kubun(rows: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """同じキーの複数行から、結果側を優先・make_date の新しいものを1行選ぶ。

    keiba.data.repository._pick_by_data_kubun と同じ規則を表全体に当てる。
    """
    rows = rows[~rows["data_kubun"].isin(keiba_config.DATA_KUBUN_DROP)]
    rows = rows[rows["data_kubun"].isin(_PRIORITY)].copy()
    rank = {kubun: i for i, kubun in enumerate(_PRIORITY)}
    rows["_rank"] = rows["data_kubun"].map(rank)
    rows = rows.sort_values(["_rank", "make_date"], ascending=[True, False], kind="mergesort")
    rows = rows.drop_duplicates(subset=list(keys), keep="first")
    return rows.drop(columns="_rank")


def _to_int(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace("", np.nan), errors="coerce").astype("Int64")


def build_runners(races: pd.DataFrame, runners: pd.DataFrame, *,
                  data: DataConfig, codes_config: CodeConfig) -> pd.DataFrame:
    """重複を除き、コードを正規化した出走表を返す。"""
    races = pick_by_data_kubun(races, ["race_id"])
    runners = pick_by_data_kubun(runners, ["race_id", "umaban"])

    races = races.copy()
    races["race_date"] = pd.to_datetime(races["race_id"].str[:8], format="%Y%m%d",
                                        errors="coerce")
    races = races[races["race_date"].notna()]
    races["track_kind"] = races["track_cd"].map(codes.track_kind)
    if data.jra_only:
        races = races[races["jyo_cd"].isin(keiba_config.JYO_CD_TO_NAME)]
    kinds = {"turf", "dirt"} | ({"jump"} if data.include_jump else set())
    races = races[races["track_kind"].isin(kinds)]
    races["kyori_m"] = _to_int(races["kyori_m"])
    races["baba_cd"] = races["baba_cd"].map(codes.baba_cd)
    races["grade_tier"] = [codes.grade_tier(g, j) for g, j in
                           zip(races["grade_cd"], races["jyoken_cd_youngest"])]
    races["distance_band"] = races["kyori_m"].map(
        lambda v: codes.distance_band(None if pd.isna(v) else int(v)))
    races = races.rename(columns={"data_kubun": "race_data_kubun"})
    # トラックコード（2009。回り・内外回り・直線）。コース適性モデル（schema 5）が使う。
    races["track_cd"] = races["track_cd"].astype(str).str.strip()
    race_cols = ["race_id", "race_date", "hasso_at", "jyo_cd", "kyori_m", "track_cd",
                 "track_kind", "distance_band", "baba_cd", "grade_tier", "race_data_kubun"]

    df = runners.merge(races[race_cols], on="race_id", how="inner")
    df["ketto_num"] = df["ketto_num"].str.strip()
    df = df[df["ketto_num"].str.strip("0") != ""]
    df["has_result"] = df["data_kubun"].isin(_RESULT_KUBUN)
    ijyo = df["result_ijyo_cd"].str.strip()
    # 出走取消・発走除外・競走除外（1/2/3）は走っていないので出走集合から抜く。
    # 競走中止・失格（4/5）は走ったので残し、3着以内ではないものとして扱う。
    # 出馬表（結果なし）の行も同じ。出馬表では通常 "0" で、取消は速報系の値で埋めてから来る。
    df = df[~ijyo.isin(keiba_config.IJYO_EXCLUDED)].copy()
    df["result_rank"] = _to_int(df["result_kakutei_jyuni"])
    df.loc[~df["has_result"], "result_rank"] = pd.NA

    df["year"] = df["race_date"].dt.year.astype(int)
    df["month"] = df["race_date"].dt.month.astype(int)
    df["sex_cd"] = df["sex_cd"].map(codes.sex_cd)
    df["barei_raw"] = df["barei"]
    df["age_from_barei"] = [
        codes.age_from_barei(b, y, kazoe_until_year=codes_config.kazoe_age_until_year)
        for b, y in zip(df["barei"], df["year"])
    ]
    df["field_size"] = df.groupby("race_id")["umaban"].transform("size").astype(int)

    has = df["has_result"]
    rank = df["result_rank"]
    # 競走中止・失格（4/5）は着順の欄に値があっても3着以内・勝ちにしない
    # （keiba.models の is_winner と同じ扱い）。
    can_finish = ~df["result_ijyo_cd"].str.strip().isin(keiba_config.IJYO_NO_TIME)
    df["target_top3"] = np.where(has, (can_finish & (rank.fillna(99) <= 3)).astype(float), np.nan)
    df["target_win"] = np.where(has, (can_finish & (rank.fillna(99) == 1)).astype(float), np.nan)
    # 1着馬とのタイム差（秒）。競走中止・失格は着差として読まない（keiba.models の has_time）。
    margin = pd.to_numeric(df["result_margin_sec"].replace("", np.nan), errors="coerce")
    df["result_margin_sec"] = margin.where(has & can_finish).astype(float)
    weight = pd.to_numeric(df["result_ba_taijyu_kg"].replace("", np.nan), errors="coerce")
    low, high = WEIGHT_RANGE_KG
    # 馬体重は発走の約1時間前に発表される直前の情報なので、結果の有無では消さない（出馬表の行に
    # 入っていれば使う）。範囲外の 000（未発表・取消）と 999（計不）は欠損。2026-09-24 の版の
    # 出馬表（data_kubun 1/2、622 行）はすべて 000 で、前日予想では欠損になる（docs/ml/README.md §12.3）
    df["result_weight_kg"] = weight.where((weight >= low) & (weight <= high)).astype(float)
    keep = ["race_id", "race_date", "hasso_at", "year", "month", "jyo_cd", "kyori_m",
            "track_cd", "track_kind", "distance_band", "baba_cd", "grade_tier", "field_size",
            "umaban", "ketto_num", "bamei", "sex_cd", "barei_raw", "age_from_barei",
            "has_result", "result_ijyo_cd", "result_rank", "result_margin_sec",
            "result_weight_kg", "target_top3", "target_win",
            "data_kubun", "race_data_kubun"]
    for col in _RUNNER_OPTIONAL:
        if col not in df:
            df[col] = ""
    # 結果の列は、結果の無い行（出馬表）では空にする（確定前の値を過去走として読まない）。
    # 競走中止・失格（4/5）の走破タイム・4角・上がりも、着差と同じく走りとして読まない
    # （keiba.models の has_time と同じ扱い。5年版の 4/5 の 6,064 行のうち 4角 2,598・タイム 303・
    # 上がり 217 行に値が入っていた）
    for col in ("result_time_sec", "result_jyuni_4c", "result_last_3f_sec"):
        df[col] = df[col].where(has & can_finish, "")
    keep += list(_RUNNER_OPTIONAL)
    df = df[keep].rename(columns={"data_kubun": "runner_data_kubun", **_RUNNER_OPTIONAL_RENAME})
    return df.sort_values(["race_date", "race_id", "umaban"], kind="mergesort").reset_index(drop=True)


def load_runners(data_dir: Path, *, data: DataConfig, codes_config: CodeConfig) -> pd.DataFrame:
    versions = resolve_race_versions(data_dir, data.race_versions)
    races, runners = load_raw(data_dir, versions)
    dropped = races.attrs.get("dropped_before_fromdate", {})
    df = build_runners(races, runners, data=data, codes_config=codes_config)
    df.attrs["race_versions"] = versions
    df.attrs["dropped_before_fromdate"] = dropped
    return df


def relevance(rows: pd.DataFrame) -> np.ndarray:
    """順位学習と nDCG の関連度（1着 3 / 2着 2 / 3着 1 / それ以外 0）。

    target_top3 と同じ規則にするため、競走中止・失格（target_top3 が 0）は着順の欄に
    値があっても 0。結果の無い行（target_top3 が NaN）も 0。
    """
    rank = rows["result_rank"].astype("Float64").fillna(99).to_numpy(dtype=float)
    return np.where(rows["target_top3"].to_numpy(dtype=float) == 1, 4.0 - rank, 0.0)
