"""調教時計の前日までの集計。"""

import sys
from pathlib import Path

from .runtime import D, check, msg

sys.path.insert(0, str(Path("src").resolve()))
import gc

import pandas as pd

from keiba_ml.features.training import training_features


def main():
    ds = []
    for lo in range(2012, 2027, 2):
        check(5)
        h = pd.read_parquet(
            D / "all.pq",
            columns=["rid", "u", "yr", "day", "id", "tr"],
            filters=[("yr", ">=", lo - 1), ("yr", "<=", lo + 1)],
        )
        q = pd.DataFrame(
            {
                "race_id": h.rid,
                "race_date": pd.to_datetime(h.day, format="%Y%m%d"),
                "ketto_num": h.id.astype("int64").astype(str),
                "chokyosi_code": h.tr,
            }
        )
        w = pd.read_parquet(
            "data/ml/cache/workouts_v4_20261209T031542Z_merged.parquet",
            filters=[
                ("day", ">=", pd.Timestamp(lo - 2, 8, 1)),
                ("day", "<", pd.Timestamp(lo + 2, 1, 1)),
            ],
        )
        a = training_features(q, w)
        d = pd.concat([h[["rid", "u", "yr"]], a], axis=1)
        d = d[d.yr >= lo].reset_index(drop=True)
        msg(lo, len(w), d.shape, d.t_oi_z.notna().mean())
        ds.append(d)
        del a, q, w, d
        gc.collect()
    pd.concat(ds, ignore_index=True).to_parquet(D / "work.pq", index=False)
