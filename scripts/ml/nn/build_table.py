"""最終モデル（20261109_training_v2/10y）と同じ設定で、2009年〜データ末尾の特徴量表を作って保存する。

出力 data/ml/explore/nn/:
  features.parquet  特徴量（FeatureSet.frame、行は rows と同じ順）
  rows.parquet      race_id / race_date / umaban / ketto_num / 結果（評価用。特徴量には入れない）
  meta.json         カテゴリ列・数値列・検査の結果
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from keiba_ml import registry  # noqa: E402
from keiba_ml.config import ML_DATA_DIR, config_from_dict  # noqa: E402
from keiba_ml.dataset import build  # noqa: E402
from keiba_ml.dataset.races import relevance  # noqa: E402
from keiba_ml.dataset.split import history_start  # noqa: E402
from keiba_ml.experiment import period_checks  # noqa: E402

RUN = ROOT / "data/ml/runs/combined/20261109_training_v2"
# 前向きの検証などで別の場所に作るときは環境変数で差し替える（既定は従来どおり）:
#   KEIBA_NN_OUT=出力先  KEIBA_ML_DIR=データセットの置き場  KEIBA_TRAINING_VERSION=調教の版
OUT = Path(os.environ.get("KEIBA_NN_OUT") or ROOT / "data/ml/explore/nn")


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    raw = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    if os.environ.get("KEIBA_TRAINING_VERSION"):
        raw["combined"]["training_version"] = os.environ["KEIBA_TRAINING_VERSION"]
    config = config_from_dict(raw, source=str(RUN / "config.json"))
    spec = registry.for_config(config)
    df, _names, manifest = build.load(Path(os.environ.get("KEIBA_ML_DIR") or ML_DATA_DIR), None)
    print("dataset", manifest["dataset_id"], len(df), "rows", flush=True)
    mism = build.config_mismatches(manifest, config)
    if mism:
        for m in mism:
            print("データセットと設定が合わない:", m, file=sys.stderr)
        raise SystemExit(2)
    train_start = date(2014, 1, 1)
    start = history_start(train_start, spec.stats_history(config))
    history = df[df["race_date"].dt.date >= start]
    print("history from", start, len(history), flush=True)
    features = spec.build_features(history, config)
    print("features", features.frame.shape, f"{time.time()-t0:.0f}s", flush=True)
    rows_index = history.index[history["has_result"]
                               & (history["race_date"].dt.date >= date(2025, 1, 1))]
    checks = period_checks(history, features, config, train_start=train_start,
                           rows_index=rows_index)
    print("checks", [(c["name"], c["status"]) for c in checks], flush=True)

    keep = [c for c in ["race_id", "race_date", "umaban", "ketto_num", "has_result",
                        "target_top3", "result_rank", "field_size", "track_kind", "jyo_cd",
                        "kyori_m", "odds", "tansho_odds", "ninki", "bamei"] if c in history.columns]
    rows = history[keep].copy()
    rows["relevance"] = relevance(history)
    rows.reset_index(drop=True).to_parquet(OUT / "rows.parquet", index=False)
    frame = features.frame.loc[history.index].reset_index(drop=True)
    frame.to_parquet(OUT / "features.parquet", index=False)
    meta = {"dataset_id": manifest["dataset_id"], "run": str(RUN),
            # 実際に使った調教の版（KEIBA_TRAINING_VERSION で差し替えたときは run の config と違う。空は CURRENT）
            "training_version": raw["combined"].get("training_version", ""),
            "cat": list(features.cat_features), "num": list(features.num_features),
            "history_columns": list(history.columns),
            "checks": [{"name": c["name"], "status": c["status"]} for c in checks]}
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print("done", f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
