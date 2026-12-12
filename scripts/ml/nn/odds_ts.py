"""時系列オッズ（data/odds_ts/raw/<YYYYMM>.bin.gz、O1 962 バイト固定長）を読み、発走 M 分前までの最後の時点の単勝・複勝オッズを作る。

O1 の位置（0 始まり）: データ区分 2、年 11:15、月日 15:19、場 19:21、回 21:23、日 23:25、R 25:27、発表月日時分 27:35、
単勝 43 から 8 バイト × 28（馬番2・オッズ4・人気2）、複勝 267 から 12 バイト × 28（馬番2・最低4・最高4・人気2）。
オッズ4桁は 0.1 倍単位。数字でないもの・0 は無し（取消・発売なし）。
同じ (レース, 発表時刻) が重なるときは後に読んだものを使う。発表時刻には年が無いので、レース日の年から組み立て、
レース日より後になったら前の年とする（年をまたぐ前日発売）。

  python scripts/ml/nn/odds_ts.py check [YYYYMM ...]   # 末尾の時点と発走時刻・確定オッズを比べる
  python scripts/ml/nn/odds_ts.py build                # 発走 5/10/30/60 分前の時点の表 data/odds_ts/pre.parquet
"""
from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data/odds_ts/raw"
REC = 962
MS = (5, 10, 30, 60)


def _odds(b: bytes) -> float:
    return int(b) / 10 if b.isdigit() and int(b) > 0 else np.nan


def parse_slots(r: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tan, fl, fh = np.full(28, np.nan), np.full(28, np.nan), np.full(28, np.nan)
    for k in range(28):
        o = 43 + 8 * k
        u = r[o:o + 2]
        if u.isdigit() and 1 <= int(u) <= 28:
            tan[int(u) - 1] = _odds(r[o + 2:o + 6])
        o = 267 + 12 * k
        u = r[o:o + 2]
        if u.isdigit() and 1 <= int(u) <= 28:
            fl[int(u) - 1] = _odds(r[o + 2:o + 6])
            fh[int(u) - 1] = _odds(r[o + 6:o + 10])
    return tan, fl, fh


def read_month(path: Path) -> tuple[pd.DataFrame, bytes]:
    """(レース, 発表時刻, データ区分) の表と生のバイト列。中身（オッズ）は parse_slots で必要なレコードだけ読む。"""
    data = gzip.open(path, "rb").read()
    assert len(data) % REC == 0, path
    n = len(data) // REC
    heads = []
    for i in range(n):
        r = data[i * REC:i * REC + 35]
        assert r[:2] == b"O1"
        heads.append((r[11:27].decode(), r[27:35].decode(), r[2:3].decode()))
    h = pd.DataFrame(heads, columns=["race_id", "mdhm", "kubun"])
    day = pd.to_datetime(h["race_id"].str[:8])
    t = pd.to_datetime(h["race_id"].str[:4] + h["mdhm"], format="%Y%m%d%H%M", errors="coerce")
    later = t > day + pd.Timedelta(days=1)
    t[later] = pd.to_datetime((h.loc[later, "race_id"].str[:4].astype(int) - 1).astype(str) + h.loc[later, "mdhm"], format="%Y%m%d%H%M")
    h["t"] = t
    return h, data


def hasso() -> pd.Series:
    out = []
    for v in ["data/_40y/versions/20261018T155011Z", "data/_40y/versions/20261209T031513Z"]:
        d = pd.read_csv(ROOT / v / "races.csv", dtype=str, usecols=["race_id", "hasso_at"])
        d = d[d["race_id"].str[:4].astype(int) >= 2018]
        out.append(d)
    d = pd.concat(out).drop_duplicates("race_id", keep="last")
    return pd.to_datetime(d.set_index("race_id")["hasso_at"].str[:16])


def snapshots(months: list[Path], post: pd.Series) -> pd.DataFrame:
    """M 分前までの最後の時点（M ∈ MS）と、末尾の時点（M = -1 と記す）の馬ごとの行。"""
    rows = []
    for p in months:
        h, data = read_month(p)
        h["i"] = np.arange(len(h))
        h = h.drop_duplicates(["race_id", "t"], keep="last")
        h["post"] = h["race_id"].map(post)
        for rid, g in h.groupby("race_id"):
            g = g.sort_values("t")
            picks = {-1: g.iloc[-1]}
            for m in MS:
                ok = g[g["t"] <= g["post"].iloc[0] - pd.Timedelta(minutes=m)]
                if len(ok):
                    picks[m] = ok.iloc[-1]
            for m, rr in picks.items():
                i = int(rr["i"])
                tan, fl, fh = parse_slots(data[i * REC:(i + 1) * REC])
                for u in np.flatnonzero(~np.isnan(tan)):
                    rows.append((rid, f"{u + 1:02d}", m, rr["t"], rr["kubun"], tan[u], fl[u], fh[u], len(g)))
    return pd.DataFrame(rows, columns=["race_id", "umaban", "M", "t", "kubun", "tan", "fuku_lo", "fuku_hi", "n_snap"])


def check(months):
    post = hasso()
    paths = [RAW / f"{m}.bin.gz" for m in months] if months else sorted(RAW.glob("*.bin.gz"))[:2]
    s = snapshots(paths, post)
    s["post"] = s["race_id"].map(post)
    s["min_before"] = (s["post"] - s["t"]).dt.total_seconds() / 60
    last = s[s["M"] == -1].drop_duplicates("race_id")
    print(f"{len(last)}R  末尾の時点の 発走までの分: 分位 {last['min_before'].quantile([0, .05, .5, .95, 1]).round(1).to_dict()}")
    print(f"末尾のデータ区分 {last['kubun'].value_counts().to_dict()}  時点の数の中央値 {last['n_snap'].median()}")
    se = pd.read_csv(ROOT / "data/_40y/versions/20261018T155011Z/race_horses.csv", dtype=str,
                     usecols=["race_id", "umaban", "result_odds"])
    se = se[se["race_id"].isin(set(s["race_id"]))]
    se["fin"] = pd.to_numeric(se["result_odds"], errors="coerce")
    for m in [-1] + list(MS):
        x = s[s["M"] == m].merge(se[["race_id", "umaban", "fin"]], on=["race_id", "umaban"])
        same = (np.abs(x["tan"] - x["fin"]) < 0.05).mean()
        lr = np.log(x["fin"] / x["tan"])
        print(f"  M={m:3d}: {x['race_id'].nunique()}R {len(x)}頭 確定オッズと一致 {same:.1%}  log(確定/その時点) の平均 {lr.mean():+.3f} 標準偏差 {lr.std():.3f}"
              f"  発走までの分の中央値 {((x['race_id'].map(post) - x['t']).dt.total_seconds() / 60).median():.1f}")


def build():
    post = hasso()
    paths = sorted(RAW.glob("*.bin.gz"))
    out = []
    for p in paths:
        out.append(snapshots([p], post))
        print(f"  {p.name} {out[-1]['race_id'].nunique()}R", flush=True)
    s = pd.concat(out, ignore_index=True)
    s.to_parquet(ROOT / "data/odds_ts/pre.parquet")
    print(f"pre.parquet {s['race_id'].nunique()}R {len(s)} 行")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2:])
    elif sys.argv[1] == "build":
        build()
