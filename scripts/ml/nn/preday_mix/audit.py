"""検証年の先頭・末尾で当日結果と未来行を伏せ、入力を作り直す。"""

import gc

import numpy as np
import pandas as pd

from ..preday_value import features
from ..preday_value.data import R, read
from . import extra, form, history
from .runtime import D, check, msg


def compare(file, day, masked):
    a = pd.read_parquet(
        D / file, filters=[("rid", ">=", day * 10**8), ("rid", "<", (day + 1) * 10**8)]
    )
    b = masked.loc[masked.rid // 10**8 == day]
    if a.empty:
        raise ValueError(f"{day} の入力がありません")
    pd.testing.assert_frame_equal(
        a.reset_index(drop=True),
        b.reset_index(drop=True),
        rtol=0,
        atol=1.0e-6,
        check_exact=False,
    )
    msg(file, day, a.shape)


def check_history(day):
    base = pd.read_parquet(D / "history.pq")
    masked = history.archive(2026, cut=day)
    cols = ["prev"] + [f"prev{i}" for i in range(1, 6)]

    def select(x):
        today = x[x.day == day]
        idx = today[cols].to_numpy()
        if not np.all(np.r_[0, x.day][idx] < day):
            raise ValueError("当日以降のレースへの参照")
        return today[["rid", "u", "J", "K", *cols]], x.iloc[np.unique(idx[idx > 0]) - 1]

    for a, b in zip(select(base), select(masked)):
        pd.testing.assert_frame_equal(a, b, rtol=0, atol=1.0e-6, check_exact=False)
    msg("history", day)


def run():
    races = pd.concat(read(R, "races", "data_kubun lap_times_sec")).drop_duplicates()
    for day in [20260104, 20261206]:
        check(6)
        h = pd.read_parquet(
            D / "all.pq", filters=[("yr", ">=", 2020), ("day", "<=", day)]
        ).reset_index(drop=True)
        m = h.day == day
        h.loc[m, "active"] = ~h.loc[m, "active"]
        for col in [
            "pos",
            "odds",
            "pop",
            "gap",
            "sec",
            "finish",
            "c1",
            "c2",
            "c3",
            "c4",
            "weight",
            "delta",
            "first",
            "last",
            "abnormal",
            "going",
        ]:
            h.loc[m, col] = np.nan
        compare("x2026.pq", day, features.features(h, 2026))
        del h
        gc.collect()
        check(6)
        compare("extra.pq", day, extra.build(2024, 2026, cut=day))
        check(6)
        compare("form.pq", day, form.build(2024, 2026, races, cut=day))
        gc.collect()
        check(6)
        check_history(day)
        gc.collect()
