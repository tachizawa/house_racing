"""学習と過去走のための確定支持率の周辺分布。"""

import numpy as np
import pandas as pd

from ..preday_value.data import P
from .runtime import D, check, msg


def main(*args):
    for bet in list(args) or ["umaren", "umatan", "sanrenpuku", "wide"]:
        check()
        dest = D / (bet + ".pq")
        if dest.exists():
            continue
        result = []
        for i, p in enumerate(P):
            file = p / ("odds_" + bet + ".csv.gz")
            cols = ["race_id", "combination", "odds"] + (
                ["odds_high"] if bet == "wide" else []
            )
            for df in pd.read_csv(
                file,
                usecols=cols,
                dtype={"race_id": str, "combination": str},
                chunksize=250000,
            ):
                yr = df.race_id.str[:4]
                df = df.loc[
                    (yr >= "2012") & ((df.race_id.str[:8] >= "20261017") == bool(i))
                ].copy()
                if df.empty:
                    continue
                df["rid"] = df.race_id.astype("int64")
                prices = df.odds if bet != "wide" else (df.odds + df.odds_high) * 0.5
                df["value"] = 1 / (prices.where(prices > 0) + 0.049)
                for j in range(3 if bet == "sanrenpuku" else 2):
                    df["u"] = df.combination.str.slice(j * 3, j * 3 + 2).astype(int)
                    r = df.groupby(["rid", "u"], sort=False).value.sum()
                    name = bet + (str(j) if bet == "umatan" else "")
                    result.append(r.rename(name).to_frame())
        x = pd.concat(result).groupby(level=[0, 1]).sum()
        x = x / x.groupby(level=0).transform("sum").replace(0, np.nan)
        msg(bet, len(x), x.index.get_level_values(0).nunique(), x.describe())
        x.astype("float32").reset_index().to_parquet(dest, index=False)
