"""出走日の前に終わったレースだけを結ぶ履歴の索引。"""

import numpy as np
import pandas as pd

from ..preday_value.features import agg
from .runtime import D, msg


def archive(hi, cut=None):
    h = pd.read_parquet(
        D / "all.pq", filters=[("yr", ">=", 2009), ("yr", "<=", hi)]
    ).reset_index(drop=True)
    for name in ["umaren", "umatan", "wide", "sanrenpuku"]:
        h = h.merge(
            pd.read_parquet(D / (name + ".pq")),
            how="left",
            validate="1:1",
            on=["rid", "u"],
        )
    for key, ki in [("sanrentan", "3"), ("sanrenpuku", "3q")]:
        from .tote import table

        r = np.load(D / "tote_rid.npy")
        p = np.load(D / f"mass_{key}.npy", mmap_mode="r")
        ids = table(key)
        eye = np.eye(18, dtype="float32")
        index = np.searchsorted(r, h.rid)
        ok = h.rid >= r[0]
        for j in range(3 if key == "sanrentan" else 1):
            a = eye[ids[:, j]] if key == "sanrentan" else eye[ids].mean(1)
            v = np.concatenate(
                [p[i : i + 1500].astype("float32") @ a for i in range(0, len(r), 1500)]
            )
            y = np.full(len(h), np.nan, dtype="float32")
            y[ok] = v[index[ok], h.u[ok].to_numpy(int) - 1]
            h["m" + ki + str(j)] = y
    cols = [
        "rid",
        "u",
        "o_wshare",
        "o_fshare",
        "o_qshare",
        "o_qroot",
        "o_wcap",
        "o_wlate0.55",
        "o_wbreadth",
        "o_wlarge",
        "o_flarge",
    ]
    m = pd.concat(
        [pd.read_parquet(D / f"o{y}.pq", columns=cols) for y in range(2012, hi + 1)]
    )
    h = h.merge(m, on=["rid", "u"], how="left", validate="1:1")
    assert h.rid.is_monotonic_increasing and not h.duplicated(["day", "id"]).any()
    if cut:
        h = h[h.day <= cut].copy()
        curr = h.day == cut
        h.loc[curr, "active"] = ~h.loc[curr, "active"]
        h.loc[
            curr,
            [
                "pos",
                "odds",
                "j",
                "kg",
                "gap",
                "weight",
                "first",
                "last",
                "finish",
                "sec",
                "pop",
                "delta",
                "going",
                "umaren",
                "umatan0",
                "umatan1",
                "wide",
                "sanrenpuku",
                "m30",
                "m31",
                "m32",
                "m3q0",
            ],
        ] = np.nan
    r = h.rid
    surf = (h.track >= 23).astype(int) + (h.track >= 50).astype(int)
    dist = h.dist
    z = h.pos.fillna(h.n)
    c = h.c1.fillna(h.c2).fillna(h.c3).fillna(h.c4)
    p = 1 / (h.odds + 0.045)
    p = p / agg(p, r, "sum")
    tm = h.sec.where(h.sec.between(dist / 21, dist / 12))
    end = h.finish.where(h.finish.between(28, 50))
    early = tm - end
    data = {
        col: h[col]
        for col in [
            "u",
            "n",
            "age",
            "sex",
            "kg",
            "region",
            "blink",
            "dist",
            "track",
            "cl",
            "spec",
            "hand",
            "venue",
            "going",
            "pos",
            "abnormal",
            "kg0",
            "c1",
            "c2",
            "c3",
            "c4",
            "pop",
            "weight",
            "delta",
        ]
    }
    data["weight"] = h.weight.where(h.weight.between(300, 700))
    data.update(
        month=h.day // 100 % 100,
        surf=surf,
        relative=h.kg - agg(h.kg, r),
        gate=(h.u - 1) / (h.n - 1),
        delay=(tm - agg(tm, r, "min")).clip(upper=6),
        gap=h.gap.clip(-5, 5),
        speed=(dist / tm).clip(13, 21),
        late=end,
        run=(tm - agg(tm, r, "median")).clip(-4, 4),
        lead=(c - 1) / (h.n - 1),
        latekick=(h.c4 - z) / (h.n - 1),
        recovery=(c - z) / (h.n - 1),
        early=(early - agg(early, r, "median")).clip(-3, 3),
        kick=(end - agg(end, r, "median")).clip(-3, 3),
        margin=(z - 1) / (h.n - 1),
        win=z.eq(1),
        plc=z.le(3),
        front=c.eq(1),
        move=h["pop"] - z,
        pace=(h["first"] - h["last"]).clip(-6, 6),
        inv=p,
        logp=np.log(p),
        prob=p * h.n,
    )
    for col in [
        "umaren",
        "umatan0",
        "umatan1",
        "sanrenpuku",
        "wide",
        "m30",
        "m31",
        "m32",
        "m3q0",
        "o_qshare",
        "o_wshare",
        "o_fshare",
        "o_qroot",
        "o_wcap",
        "o_wlate0.55",
        "o_wbreadth",
    ]:
        data["l" + col] = np.log(h[col] + 1e-5)
    for a, b in [
        ("umaren", "o_qshare"),
        ("umaren", "o_qroot"),
        ("umatan0", "umatan1"),
        ("m30", "m32"),
        ("m30", "umatan0"),
        ("m31", "m32"),
        ("wide", "m3q0"),
        ("wide", "umaren"),
    ]:
        data["z" + a + b] = (data["l" + a] - data["l" + b]).clip(-3, 3)
    for col in [
        "o_wshare",
        "o_wcap",
        "o_wlate0.55",
        "o_wbreadth",
        "o_fshare",
        "umatan0",
        "m30",
    ]:
        data["d" + col] = (data["logp"] - data["l" + col]).clip(-3, 3)
    for col in ["o_wlarge", "o_flarge"]:
        data[col] = h[col]
    data["jump"] = surf.eq(2)
    data["distance"] = np.log(dist)
    data["firstActive"] = h.active.astype(float)
    a = pd.DataFrame(data).astype("float32")
    # map only earlier starts, never same-day outcomes
    prev = (
        pd.Series(np.arange(len(h)) + 1)
        .where(h.active)
        .groupby(h.id, sort=False)
        .ffill()
        .groupby(h.id, sort=False)
        .shift()
        .fillna(0)
        .astype("int32")
        .to_numpy()
    )
    block = h[["rid", "u", "yr", "day", "date", "J", "K", "tr", "j", "frame"]].copy()
    block["prev"] = prev
    for k in range(1, 8):
        block["prev" + str(k)] = np.r_[0, prev][
            block["prev" if k == 1 else "prev" + str(k - 1)]
        ]
    assert np.all(np.r_[-1, h.day][prev] < h.day)
    return pd.concat([block, a.drop(columns="u")], axis=1)


def main():
    x = archive(2026)
    x.to_parquet(D / "history.pq", index=False)
    msg(x.shape, x.rid.max())
    del x
