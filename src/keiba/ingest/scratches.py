"""速報系の出走取消・競走除外（AV）を速報開催情報 0B14 から読む。

0B14（WE 天候馬場・AV 取消除外・TC 発走時刻変更・JC 騎手変更・CC コース変更）の key は開催日 YYYYMMDD。
0B16 は JVRTOpen が -114 で使えない（2026-12-12 実測）。

蓄積系の出馬表（RACE の SE）は取消で更新されず result_ijyo_cd が "0" のままなので、
前日・当日の予想前にここで取消を知る。JV-Link アクセスと分解だけを持つ。

AV の位置（JV-Data 仕様書 4.9.0.1 の103。レコード長 78）:
  1-2 "AV" / 3 データ区分（1:出走取消 2:競走除外）/ 4-11 作成日 /
  12-27 RACE_ID（年4・月日4・場2・回2・日目2・R2）/ 28-35 発表月日時分 /
  36-37 馬番 / 38-73 馬名 / 74-76 事由区分 / 77-78 CRLF

ijyo_cd への対応（config.IJYO_EXCLUDED = {"1","2","3"} と同じ符号）:
  データ区分 1（出走取消）-> "1"、2（競走除外）-> "3"。
  "2"（発走除外）は AV に区別が無く、結果が来るまで出ない。
"""
from __future__ import annotations

import pandas as pd

from keiba.ingest import jvlink as J
from keiba.ingest.records import _race_id, _text, _require_length, record_spec

AV_LENGTH = 78
_KUBUN_TO_IJYO = {"1": "1", "2": "3"}
COLUMNS = ["race_id", "umaban", "ijyo_cd"]


def parse_av(raw: bytes) -> dict:
    _require_length(raw, AV_LENGTH)
    if record_spec(raw) != "AV":
        raise ValueError(f"AV ではないレコードです: {record_spec(raw)!r}")
    kubun = _text(raw, 3, 1)
    if kubun not in _KUBUN_TO_IJYO:
        raise ValueError(f"AV のデータ区分が想定外です: {kubun!r}")
    return {"race_id": _race_id(raw), "umaban": _text(raw, 36, 2),
            "ijyo_cd": _KUBUN_TO_IJYO[kubun], "jiyu": _text(raw, 74, 3),
            "bamei": _text(raw, 38, 36)}


def fetch_scratches(day: str) -> pd.DataFrame:
    """開催日 day（YYYYMMDD）の取消・除外を返す。データ無し（-1）は空の表。"""
    link = J.open_link()
    try:
        code = link.JVRTOpen("0B14", day)
        if code == -1:
            return pd.DataFrame(columns=COLUMNS)
        if code != 0:
            raise RuntimeError(f"JVRTOpen(0B14, {day}) が {code} を返しました")
        rows = [parse_av(r) for r in J.read_open_dataspec(link, 0)
                if r[:2] == b"AV"]
    finally:
        link.JVClose()
    df = pd.DataFrame(rows, columns=COLUMNS + ["jiyu", "bamei"])[COLUMNS]
    df = df.drop_duplicates(["race_id", "umaban"], keep="last")
    return df.sort_values(["race_id", "umaban"]).reset_index(drop=True)
