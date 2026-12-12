"""固定した主規則（data/ml/explore/nn/roi_rule.json）をテスト期間に1回だけ当てる。

実行は data/ml/explore/nn/roi_final_runs.jsonl に記録し、同じ規則の2回目は拒む（--rerun-reason を付けたときだけ、理由を残して再実行）。

  python scripts/ml/nn/roi_final.py [--rerun-reason "..."]
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roi_lib as R  # noqa: E402

RULE = R.MAIN / "roi_rule.json"
LOG = R.MAIN / "roi_final_runs.jsonl"


def semantic_key(rule: dict) -> str:
    return json.dumps({k: rule[k] for k in ("name", "threshold", "min_field", "test_period")}, sort_keys=True)


def prediction_hashes() -> dict[str, str]:
    out = {}
    for table, run, period, _ in R.SOURCES:
        for f in sorted((table / run).glob(f"seed[0-2]_global_{period}.parquet")):
            out[str(f.relative_to(R.ROOT)).replace("\\", "/")] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    return out


def main():
    raw = RULE.read_bytes()
    rule = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    reason = sys.argv[sys.argv.index("--rerun-reason") + 1] if "--rerun-reason" in sys.argv else None
    prev = [json.loads(x) for x in LOG.read_text(encoding="utf-8").splitlines()] if LOG.exists() else []
    # 空白などの書き換えで通らないよう、ファイルのハッシュに加えて意味のある項目（名前・閾値・頭数・期間）でも照合する
    key = semantic_key(rule)
    if any(p["rule_sha256"] == digest or p.get("rule_key") == key or p.get("rule") == rule["name"] for p in prev) and not reason:
        raise SystemExit("この規則はテスト期間に当て済み。再実行は --rerun-reason を付ける")
    a, b = rule["test_period"]
    h = R.horse_table()
    pay = R.Payouts()
    h = h[(h["date"] >= a) & (h["date"] <= b) & h["race_id"].isin(pay.races) & (h["fs"] >= rule["min_field"])]
    s = h[h["qn"] >= rule["threshold"]]
    cv = np.array([pay.ticket(r, "複勝", (u,)) for r, u in zip(s["race_id"], s["umaban"])])
    cost, ret = cv[:, 0], cv[:, 1]
    d = R.roi_ci(cost, ret, s["date"].to_numpy(), n_boot=10000, seed=0)
    lower = min(d["lo"], d["m2se"])
    passed = bool(lower >= 0.900)
    by_year = {}
    for y in sorted(s["date"].dt.year.unique()):
        m = (s["date"].dt.year == y).to_numpy()
        dy = R.roi_ci(cost[m], ret[m], s["date"].to_numpy()[m], n_boot=10000, seed=0)
        by_year[int(y)] = {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in dy.items()}
    out = {"at": datetime.now(timezone.utc).isoformat(), "rule": rule["name"], "rule_sha256": digest, "rule_key": key,
           "rerun_reason": reason, "market_versions": R.market_versions(), "predictions_sha256_16": prediction_hashes(),
           "period": [str(s["date"].min().date()), str(s["date"].max().date())], "races_in_period": int(h["race_id"].nunique()),
           "refunded_tickets": int((cost == 0).sum()),
           **{k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in d.items()},
           "lower": round(float(lower), 4), "passed": passed, "by_year": by_year}
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"規則 {rule['name']}（qn ≥ {rule['threshold']}、複勝）テスト期間 {out['period'][0]}〜{out['period'][1]}（{out['races_in_period']}R）")
    print("  " + R.fmt(d))
    print(f"  判定に使う下限 {lower:.4f} → {'達成' if passed else '未達'}")
    for y, dy in by_year.items():
        print(f"  {y}: " + R.fmt(dy))


if __name__ == "__main__":
    main()
