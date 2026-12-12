"""3連複の参考の規則（data/ml/explore/nn/roi_trio_rule.json）を盲検 C（2024〜2025）に1回だけ当てる。

  python scripts/ml/nn/roi_trio_c.py [count]
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roi_lib as R  # noqa: E402

RULE = R.MAIN / "roi_trio_rule.json"
LOG = R.MAIN / "roi_trio_runs.jsonl"


def main():
    raw = RULE.read_bytes()
    rule = json.loads(raw)
    a, b = rule["blind_period"]
    h = R.horse_table().drop(columns=["t3", "rank"])
    pay = R.Payouts()
    h = h[(h["date"] >= a) & (h["date"] <= b) & (h["rk"] <= 3) & h["race_id"].isin(pay.races)]
    r = h.groupby("race_id").agg(date=("date", "first"), eh_n=("eh_n", "first"), picks=("umaban", list))
    s = r[(r["eh_n"] >= rule["eh_min"]) & (r["picks"].str.len() == 3)]
    print(f"盲検 C {len(r)}R、買う {len(s)}点")
    if sys.argv[1:] == ["count"]:
        return
    prev = [json.loads(x) for x in LOG.read_text(encoding="utf-8").splitlines()] if LOG.exists() else []
    if any(p["rule"] == rule["name"] for p in prev):
        raise SystemExit("この規則は盲検 C に当て済み")
    cv = np.array([pay.ticket(rid, "3連複", tuple(p)) for rid, p in zip(s.index, s["picks"])])
    d = R.roi_ci(cv[:, 0], cv[:, 1], s["date"].to_numpy(), n_boot=10000, seed=0)
    by = {}
    for y in sorted(s["date"].dt.year.unique()):
        m = (s["date"].dt.year == y).to_numpy()
        by[int(y)] = R.roi_ci(cv[m, 0], cv[m, 1], s["date"].to_numpy()[m], n_boot=10000)
    clean = lambda x: {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in x.items()}  # noqa: E731
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(), "rule": rule["name"],
                            "rule_sha256": hashlib.sha256(raw).hexdigest(), **clean(d),
                            "by_year": {k: clean(v) for k, v in by.items()}}, ensure_ascii=False) + "\n")
    print("盲検 C: " + R.fmt(d))
    for y, v in by.items():
        print(f"  {y}: " + R.fmt(v))


if __name__ == "__main__":
    main()
