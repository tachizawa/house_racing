"""固定版のレース・出走馬の整形と学習用ラベルの作成。"""

from pathlib import Path
import numpy as np
import pandas as pd

R = (
    Path("data/_40y/versions/20261018T155011Z"),
    Path("data/_fwd/versions/20261209T031513Z"),
)
P = (
    Path("data/_40y/market/versions/20261018T155015Z"),
    Path("data/_fwd_market/versions/20261209T085753Z"),
)
RACE = dict(
    kyori_m="dist",
    track_cd="track",
    jyoken_cd_youngest="cond",
    class_level="cl",
    syubetu_cd="spec",
    jyuryo_cd="hand",
    baba_cd="going",
    toroku_tosu="n",
    first_3f_sec="first",
    last_3f_sec="last",
)
HORSE = dict(
    umaban="u",
    wakuban="frame",
    ketto_num="id",
    sex_cd="sex",
    barei="age",
    futan_kg="kg",
    futan_before_kg="kg0",
    kisyu_code="j",
    kisyu_code_before="j0",
    tozai_cd="region",
    chokyosi_code="tr",
    blinker="blink",
    result_ijyo_cd="abnormal",
    result_kakutei_jyuni="pos",
    result_time_sec="sec",
    result_margin_sec="gap",
    result_jyuni_1c="c1",
    result_jyuni_2c="c2",
    result_jyuni_3c="c3",
    result_jyuni_4c="c4",
    result_last_3f_sec="finish",
    result_ba_taijyu_kg="weight",
    result_zogen_sa_kg="delta",
    result_odds="odds",
    result_ninki="pop",
)


def read(paths, f, cols, types=None):
    for i, p in enumerate(paths):
        for df in pd.read_csv(
            p / (f + ".csv"),
            usecols=["race_id"] + cols.split(),
            dtype={"race_id": str, **(types or {})},
            chunksize=150000,
            low_memory=False,
        ):
            if "data_kubun" in df:
                df = df[df.data_kubun.astype(str).eq("7")].drop(columns="data_kubun")
            df = df[df.race_id.str.fullmatch(r"\d{16}")].copy()
            df["race_id"] = df.race_id.astype("int64")
            df = df[(df.race_id // 10**8 >= 20261017) == bool(i)]
            if not df.empty:
                yield df.rename(columns={"race_id": "rid"})


def entries():
    chunks = read(R, "race_horses", "data_kubun " + " ".join(HORSE))
    for d in chunks:
        d = d.rename(columns=HORSE)
        for c in HORSE.values():
            d[c] = pd.to_numeric(d[c], errors="raise").astype(
                "float32" if c != "id" else "float64"
            )
        yield d


def prepare(folder: Path):
    r = (
        pd.concat(read(R, "races", "data_kubun " + " ".join(RACE)))
        .rename(columns=RACE)
        .drop_duplicates()
    )
    h = (
        pd.concat(entries())
        .drop_duplicates()
        .sort_values(["rid", "u"], ignore_index=True)
    )
    h = h[h.rid >= 1986 * 10**12].merge(r, on="rid", how="left", validate="m:1")
    if (
        h.duplicated(["rid", "u"]).any()
        or not h.groupby("rid").u.transform("size").eq(h.n).all()
    ):
        raise ValueError("登録馬の重複か欠落")
    h["yr"] = h.rid // 10**12
    h["day"] = h.rid // 10**8
    h["venue"] = h.rid // 10**6 % 100
    h["date"] = (
        pd.to_datetime(h.day, format="%Y%m%d") - pd.Timestamp("1986-01-01")
    ).dt.days
    h["J"] = h.j0.where(h.j0 > 0, h.j)
    h["K"] = h.kg0.where(h.kg0 > 0, h.kg)
    h["age"] = h.age - (h.yr < 2001)
    h["active"] = ~h.abnormal.isin([1, 2, 3])
    for c in [*RACE.values(), "venue", "date"]:
        h[c] = h[c].astype("float32")
    h.to_parquet(folder / "all.pq", index=False)


def labels(folder, start, end):
    """学習対象の過去年の行だけを抽出する。2016〜18は学習から除外。"""
    h = pd.read_parquet(
        folder / "all.pq",
        columns=["rid", "u", "active", "odds", "pos"],
        filters=[("yr", ">=", start), ("yr", "<=", end)],
    )
    chunks = []
    for p in read(
        P, "payouts", "bet_type combination payout_yen", {"combination": str}
    ):
        year = p.rid // 10**12
        keep = year.between(start, end) & ~year.between(2016, 2018)
        chunks.append(p[keep & p.bet_type.isin(["tansyo", "fukusyo"])])
    v = pd.concat(chunks)
    v["u"] = v.combination.astype(int)
    t = v.pivot(
        index=["rid", "u"], columns="bet_type", values="payout_yen"
    ).reset_index()
    return h.merge(t, how="left", on=["rid", "u"], validate="1:1")


def data(folder, start, end, years):
    blocks = [
        pd.read_parquet(
            folder / f"x{lo}.pq", filters=[("yr", ">=", start), ("yr", "<=", end)]
        )
        for lo in range(1990, 2027, 4)
        if lo <= end and lo + 3 >= start
    ]
    d = pd.concat(blocks, ignore_index=True)
    return d[d.yr.isin(years)].reset_index(drop=True)


def soft(x, r):
    a = pd.Series(np.exp(np.asarray(x, dtype=float))).fillna(0)
    return (
        a / a.groupby(np.asarray(r), sort=False).transform("sum").clip(lower=1.0e-10)
    ).to_numpy()
