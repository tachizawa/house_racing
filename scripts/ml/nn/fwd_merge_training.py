"""前向きの検証用: 調教の版を「cutoff より前は base、以降は recent」で統合し、data/training/versions/<id> に置く（CURRENT は変えない）。

20261122T002314Z（base 20261108T122115Z、cutoff 2026-11-01）と同じ規則。
base・recent は書き込みが完了した版であること（manifest の status）。調教日が空の行があれば止まる。
cutoff の前後に空白がないこと（base の最終日 ≥ cutoff の前日、recent の初日 ≤ cutoff）も確かめる。
入力をすべて検査してから、実行ごとに別の一時ディレクトリ（<OUT_ID>.<乱数>.partial）に書いて名前を変える。
失敗したら一時ディレクトリは消すので、OUT_ID も途中の物も残らない（同じ OUT_ID の並行実行は後から名前を変える方が失敗する）。

  python scripts/ml/nn/fwd_merge_training.py BASE_DIR RECENT_DIR OUT_ID [--cutoff 2026-11-01]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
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
    # 入力を先にすべて検査する（一時ディレクトリを作る前に止まる）
    merged = {}
    day_before = (cutoff - timedelta(days=1)).isoformat()
    for name, rec in [("slope.csv.gz", "HC"), ("wood.csv.gz", "WC")]:
        b = pd.read_csv(base / name, dtype=str)
        r = pd.read_csv(recent / name, dtype=str)
        if list(b.columns) != list(r.columns):
            raise SystemExit(f"{name}: base と recent の列が違う")
        for label, d in (("base", b), ("recent", r)):
            blank = int(d["chokyo_date"].isna().sum())
            if blank:
                raise SystemExit(f"{name}: {label} に調教日が空の行が {blank} 件ある（どちらの版にも入れられない）")
        if b["chokyo_date"].max() < day_before:
            raise SystemExit(f"{name}: base の最終日 {b['chokyo_date'].max()} が cutoff の前日 {day_before} に届かない（間が抜ける）")
        if r["chokyo_date"].min() > a.cutoff:
            raise SystemExit(f"{name}: recent の初日 {r['chokyo_date'].min()} が cutoff {a.cutoff} より後（間が抜ける）")
        merged[name] = (rec, pd.concat([b[b["chokyo_date"] < a.cutoff], r[r["chokyo_date"] >= a.cutoff]], ignore_index=True))
        print(name, "base", (b["chokyo_date"] < a.cutoff).sum(), "recent", (r["chokyo_date"] >= a.cutoff).sum(),
              "max date", merged[name][1]["chokyo_date"].max())
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"{a.out_id}.", suffix=".partial", dir=out.parent))
    try:
        write(tmp, out, merged, bm, a, base, recent)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print("wrote", out)


def write(tmp: Path, out: Path, merged: dict, bm: dict, a, base: Path, recent: Path) -> None:
    files, counts = [], {}
    for name, (rec, m) in merged.items():
        m.to_csv(tmp / name, index=False, compression="gzip")
        files.append({"name": name, "rows": len(m), "bytes": (tmp / name).stat().st_size,
                      "sha256": hashlib.sha256((tmp / name).read_bytes()).hexdigest()})
        counts[rec] = len(m)
    man = {**bm, "version_id": a.out_id, "fetched_at": datetime.now(timezone.utc).isoformat(), "option": "merged",
           "files": files, "record_counts": counts, "status": "complete",
           "merged_from": {"base": base.name, "recent": recent.name, "cutoff_date": a.cutoff,
                           "rule": "chokyo_date < cutoff は base、それ以降は recent（前向きの検証用。CURRENT は変えない）"}}
    (tmp / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.rename(out)   # out が既にあれば失敗する（並行実行の後の方）


if __name__ == "__main__":
    main()
