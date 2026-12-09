"""前向きの検証用: 調教の版を「cutoff より前は base、以降は recent」で統合し、data/training/versions/<id> に置く（CURRENT は変えない）。

20261122T002314Z（base 20261108T122115Z、cutoff 2026-11-01）と同じ規則。

  python scripts/ml/nn/fwd_merge_training.py BASE_DIR RECENT_DIR OUT_ID [--cutoff 2026-11-01]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("recent")
    ap.add_argument("out_id")
    ap.add_argument("--cutoff", default="2026-11-01")
    a = ap.parse_args()
    base, recent = Path(a.base), Path(a.recent)
    out = ROOT / "data/training/versions" / a.out_id
    assert not out.exists(), out
    out.mkdir(parents=True)
    files, counts = [], {}
    for name, rec in [("slope.csv.gz", "HC"), ("wood.csv.gz", "WC")]:
        b = pd.read_csv(base / name, dtype=str)
        r = pd.read_csv(recent / name, dtype=str)
        assert list(b.columns) == list(r.columns), name
        m = pd.concat([b[b["chokyo_date"] < a.cutoff], r[r["chokyo_date"] >= a.cutoff]], ignore_index=True)
        m.to_csv(out / name, index=False, compression="gzip")
        files.append({"name": name, "rows": len(m), "bytes": (out / name).stat().st_size,
                      "sha256": hashlib.sha256((out / name).read_bytes()).hexdigest()})
        counts[rec] = len(m)
        print(name, "base", (b["chokyo_date"] < a.cutoff).sum(), "recent", (r["chokyo_date"] >= a.cutoff).sum(),
              "max date", m["chokyo_date"].max())
    bm = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    man = {**bm, "version_id": a.out_id, "fetched_at": datetime.now(timezone.utc).isoformat(), "option": "merged",
           "files": files, "record_counts": counts, "status": "complete",
           "merged_from": {"base": base.name, "recent": recent.name, "cutoff_date": a.cutoff,
                           "rule": "chokyo_date < cutoff は base、それ以降は recent（前向きの検証用。CURRENT は変えない）"}}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
