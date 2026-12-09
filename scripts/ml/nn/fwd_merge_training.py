"""前向きの検証用: 調教の版を「cutoff より前は base、以降は recent」で統合し、data/training/versions/<id> に置く（CURRENT は変えない）。

20261122T002314Z（base 20261108T122115Z、cutoff 2026-11-01）と同じ規則。
base・recent は書き込みが完了した版であること（manifest の status）。調教日が空の行があれば止まる。
<OUT_ID>.partial に書いてから名前を変えるので、途中で落ちても OUT_ID は残らない（.partial は次の実行で作り直す）。

  python scripts/ml/nn/fwd_merge_training.py BASE_DIR RECENT_DIR OUT_ID [--cutoff 2026-11-01]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from keiba.ingest.store import read_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("recent")
    ap.add_argument("out_id")
    ap.add_argument("--cutoff", default="2026-11-01")
    a = ap.parse_args()
    try:
        cutoff = date.fromisoformat(a.cutoff)
    except ValueError:
        ap.error(f"--cutoff は YYYY-MM-DD: {a.cutoff}")
    if cutoff.isoformat() != a.cutoff:
        ap.error(f"--cutoff は YYYY-MM-DD（ゼロ埋め）: {a.cutoff}")
    base, recent = Path(a.base), Path(a.recent)
    bm = read_manifest(base)          # 完了していない版は拒否される
    read_manifest(recent)
    out = ROOT / "data/training/versions" / a.out_id
    if out.exists():
        ap.error(f"{out} は既にある")
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    files, counts = [], {}
    for name, rec in [("slope.csv.gz", "HC"), ("wood.csv.gz", "WC")]:
        b = pd.read_csv(base / name, dtype=str)
        r = pd.read_csv(recent / name, dtype=str)
        if list(b.columns) != list(r.columns):
            raise SystemExit(f"{name}: base と recent の列が違う")
        for label, d in (("base", b), ("recent", r)):
            blank = int(d["chokyo_date"].isna().sum())
            if blank:
                raise SystemExit(f"{name}: {label} に調教日が空の行が {blank} 件ある（どちらの版にも入れられない）")
        m = pd.concat([b[b["chokyo_date"] < a.cutoff], r[r["chokyo_date"] >= a.cutoff]], ignore_index=True)
        m.to_csv(tmp / name, index=False, compression="gzip")
        files.append({"name": name, "rows": len(m), "bytes": (tmp / name).stat().st_size,
                      "sha256": hashlib.sha256((tmp / name).read_bytes()).hexdigest()})
        counts[rec] = len(m)
        print(name, "base", (b["chokyo_date"] < a.cutoff).sum(), "recent", (r["chokyo_date"] >= a.cutoff).sum(),
              "max date", m["chokyo_date"].max())
    man = {**bm, "version_id": a.out_id, "fetched_at": datetime.now(timezone.utc).isoformat(), "option": "merged",
           "files": files, "record_counts": counts, "status": "complete",
           "merged_from": {"base": base.name, "recent": recent.name, "cutoff_date": a.cutoff,
                           "rule": "chokyo_date < cutoff は base、それ以降は recent（前向きの検証用。CURRENT は変えない）"}}
    (tmp / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.rename(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
