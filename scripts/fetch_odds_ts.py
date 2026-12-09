"""時系列オッズ（単複枠、速報系 0B41）を JVRTOpen でレースごとに取り、生レコードのまま保存する。

キー YYYYMMDDJJRR（race_id の先頭10桁 + レース番号2桁）。1レースぶんの O1 レコード（962 バイト固定長、データ区分 1 = 中間 など）を
data/odds_ts/raw/<YYYYMM>.bin.gz に追記し、取得済みのキーと件数を data/odds_ts/index.tsv に残す（途中で止めても続きから再開できる）。
対象のレースは NN の表（data/ml/explore/nn と nn_fwd の rows.parquet。平地の中央競馬）。

  python scripts/fetch_odds_ts.py --from 20190101 --to 20261206 [--limit N]
"""
from __future__ import annotations

import argparse
import gzip
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from keiba.ingest import jvlink as J  # noqa: E402

OUT = ROOT / "data/odds_ts"
INDEX = OUT / "index.tsv"
REC_LEN = 962


def race_keys(a: str, b: str) -> list[str]:
    ids = set()
    for t in ["data/ml/explore/nn", "data/ml/explore/nn_fwd"]:
        r = pd.read_parquet(ROOT / t / "rows.parquet", columns=["race_id"])
        ids |= set(r["race_id"].unique())
    keys = sorted({i[:10] + i[14:16] for i in ids if a <= i[:8] <= b})
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="a", required=True)
    ap.add_argument("--to", dest="b", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    done = set()
    if INDEX.exists():
        done = {line.split("\t")[0] for line in INDEX.read_text(encoding="utf-8").splitlines() if line}
    keys = [k for k in race_keys(args.a, args.b) if k not in done]
    if args.limit:
        keys = keys[:args.limit]
    print(f"取得するレース {len(keys)}（取得済み {len(done)}）", flush=True)
    link = J.open_link()
    t0 = time.time()
    with INDEX.open("a", encoding="utf-8") as idx:
        for n, key in enumerate(keys, 1):
            for attempt in range(5):
                code = link.JVRTOpen("0B41", key)
                if code in (0, -1):
                    break
                link.JVClose()
                time.sleep(2 + 3 * attempt)
            recs = list(J.read_open_dataspec(link, 0)) if code == 0 else []
            link.JVClose()
            bad = [r for r in recs if len(r) != REC_LEN or r[:2] != b"O1"]
            if bad:
                raise SystemExit(f"{key}: O1 以外か長さの違うレコード {len(bad)} 件")
            if recs:
                with gzip.open(OUT / "raw" / f"{key[:6]}.bin.gz", "ab") as f:
                    f.write(b"".join(recs))
            idx.write(f"{key}\t{code}\t{len(recs)}\n")
            idx.flush()
            if n % 200 == 0:
                el = time.time() - t0
                print(f"  {n}/{len(keys)} {key} 経過 {el / 60:.1f} 分、残り約 {el / n * (len(keys) - n) / 60:.0f} 分", flush=True)
    print(f"完了 {len(keys)} レース {(time.time() - t0) / 60:.1f} 分", flush=True)


if __name__ == "__main__":
    main()
