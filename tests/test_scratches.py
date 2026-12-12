"""速報系 AV（出走取消・競走除外）の分解。位置は JV-Data 仕様書 4.9.0.1 の103。"""
import pandas as pd
import pytest

from keiba.ingest import scratches as S


def _av(kubun="1", race=("2026", "1212", "05", "05", "09", "09"), umaban="07",
        name="テストウマ", jiyu="001", length=78):
    parts = [b"AV", kubun.encode(), b"20261211",
             *(p.encode() for p in race), b"12111530", umaban.encode(),
             name.encode("cp932").ljust(36, b" "), jiyu.encode(), b"\r\n"]
    raw = b"".join(parts)
    assert len(raw) == 78
    return raw[:length].ljust(length, b" ")


def test_parse_av_scratch():
    r = S.parse_av(_av())
    assert r == {"race_id": "2026121205050909", "umaban": "07", "ijyo_cd": "1",
                 "jiyu": "001", "bamei": "テストウマ"}


def test_parse_av_exclusion_maps_to_3():
    assert S.parse_av(_av(kubun="2"))["ijyo_cd"] == "3"


def test_parse_av_bad_length():
    with pytest.raises(ValueError):
        S.parse_av(_av(length=80))


def test_parse_av_wrong_record():
    raw = b"RA" + _av()[2:]
    with pytest.raises(ValueError):
        S.parse_av(raw)


class _Link:
    def __init__(self, code, recs):
        self.code, self.recs, self.closed = code, recs, False

    def JVRTOpen(self, spec, key):
        self.opened = (spec, key)
        return self.code

    def JVClose(self):
        self.closed = True


def test_fetch_scratches_no_data_is_empty(monkeypatch):
    link = _Link(-1, [])
    monkeypatch.setattr(S.J, "open_link", lambda: link)
    df = S.fetch_scratches("20261212")
    assert list(df.columns) == ["race_id", "umaban", "ijyo_cd"] and df.empty
    assert link.opened == ("0B14", "20261212") and link.closed


def test_fetch_scratches_rows(monkeypatch):
    link = _Link(0, None)
    monkeypatch.setattr(S.J, "open_link", lambda: link)
    recs = [_av(), _av(umaban="03", kubun="2"), b"JC" + b" " * 20, _av()]
    monkeypatch.setattr(S.J, "read_open_dataspec", lambda l, n: iter(recs))
    df = S.fetch_scratches("20261212")
    assert df.to_dict("records") == [
        {"race_id": "2026121205050909", "umaban": "03", "ijyo_cd": "3"},
        {"race_id": "2026121205050909", "umaban": "07", "ijyo_cd": "1"}]


def test_fetch_scratches_error_code(monkeypatch):
    link = _Link(-203, [])
    monkeypatch.setattr(S.J, "open_link", lambda: link)
    with pytest.raises(RuntimeError):
        S.fetch_scratches("20261212")
