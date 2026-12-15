"""過去の時計、通過順、展開と相手の実績。"""

import gc

import numpy as np
import pandas as pd

from ..preday_value.data import R, read
from ..preday_value.features import agg, daily
from .runtime import D, check, msg


def build(lo, hi, races, cut=0):
    h = pd.read_parquet(
        D / "all.pq", filters=[("yr", ">=", lo - 6), ("yr", "<=", hi)]
    ).reset_index(drop=True)
    h = h.merge(races, on="rid", how="left", validate="m:1")
    assert h.rid.is_monotonic_increasing and not h.duplicated(["day", "id"]).any()
    if cut:
        h = h[h.day <= cut].copy()
        m = h.day == cut
        h.loc[m, "active"] = ~h.loc[m, "active"]
        for c in [
            "odds",
            "pop",
            "sec",
            "c1",
            "c2",
            "c3",
            "c4",
            "finish",
            "weight",
            "pos",
            "first",
            "last",
            "going",
        ]:
            h.loc[m, c] = np.nan
        h.loc[m, "lap_times_sec"] = None
    r = h.rid
    day = h.day

    ids = h.id
    d = h.dist.astype(float)
    x = h.active
    s = (h.track >= 23).astype(int) + (h.track >= 50).astype(int)
    g = (
        h.venue.astype("int64") * 1000000
        + h.track.astype("int64") * 10000
        + h.dist.astype("int64")
    )
    meet = day * 1000 + h.venue.astype("int64") * 10 + s
    gate = (h.u - 1) / (h.n - 1)
    prior = (
        pd.Series(np.arange(len(h)) + 1)
        .where(x)
        .groupby(ids, sort=False)
        .ffill()
        .groupby(ids, sort=False)
        .shift()
        .fillna(0)
        .astype(int)
        .to_numpy()
    )
    ix = [prior]
    for _ in range(7):
        ix.append(np.r_[0, prior][ix[-1]])
    assert np.all(np.r_[-1, day][prior] < day)

    def lag(v, j=0, fill=np.nan):
        return pd.Series(np.r_[fill, v.to_numpy()][ix[j]])

    def hist(v, n=5):
        return pd.concat([lag(v, j) for j in range(n)], axis=1)

    def norm(v, key, shrink=0):
        return daily(v, key, day) / (
            daily(v.notna().astype(float), key, day) + shrink
        ).replace(0, np.nan)

    out = {}
    mon = (day // 100) % 100
    t = h.sec.where(h.sec.between(d / 21, d / 12))
    l = h.finish.where(h.finish.between(28, 50))
    c = h.c1.fillna(h.c2).fillna(h.c3).fillna(h.c4)
    pace = 1 - (c - 1) / (h.n - 1)
    turn = 1 - (h.c4 - 1) / (h.n - 1)
    rank = 1 - (h.pos.fillna(h.n) - 1) / (h.n - 1)
    rate = 1 / (h.odds + 0.045)
    p = (rate / agg(rate, r, "sum")).where(x)
    logp = np.log(p)
    # Track/day correction, adapted for age, class, weight and trip length
    level = (
        h.cl.clip(lower=1, upper=6) * 0.38
        - (4 - h.age - (mon - 1) / 12).clip(lower=0) * 0.95
    )
    grade = agg(level, r)
    base = t + (grade - (h.kg - 55) * 0.062) * d / 1600
    gap = (agg(t, r, "median") - t).clip(-4, 4)
    early = ((agg(t - l, r, "median") - (t - l)) * 1000 / (d - 600)).clip(-3, 3)
    kick = (agg(l, r, "median") - l).clip(-3, 3)
    raw = ((norm(base, g) - t) * 1600 / d).clip(-7, 7)
    track = (
        agg(raw - grade, meet, "median") * 0.65 + agg(raw - grade, meet) * 0.35
    ).clip(-5, 5)
    speed = (raw - track).clip(-5, 6)
    rawl = (norm(l, g) - l).clip(-5, 5)
    back = rawl - agg(rawl, meet) * 0.5 + grade * 0.22
    later = agg(back, r) - grade * 0.22
    v = agg(speed, r) - grade
    tempo = (v - later) * 0.5 - later
    side = gate - 0.5
    bias = agg(side * gap, meet)
    press = agg((pace - 0.5) * gap, meet)
    corrected = speed - 0.55 * side * bias / 0.10 - 0.5 * (pace - 0.5) * press / 0.12
    cspd = corrected + 0.4 * (pace - 0.5) * tempo
    load = (h.kg - 55) * 0.062
    form = (speed + load + corrected + cspd + gap + grade) / 4
    # section times from previous starts
    first = h.drop_duplicates("rid")
    splits = first.lap_times_sec.str.split(";", expand=True).apply(
        pd.to_numeric, errors="coerce"
    )
    values = splits.to_numpy(float)
    n = np.isfinite(values).sum(1)
    cols = np.arange(values.shape[1])[None, :]

    def seg(lo, hi):
        mask = (cols >= n[:, None] + lo) & (cols < n[:, None] + hi) & (cols > 0)
        a = np.where(mask, values, np.nan)
        return r.map(
            pd.Series(
                np.nansum(a, 1) / np.maximum(1, mask.sum(1)), index=first.rid
            ).where(mask.sum(1) > 0)
        )

    accel = (seg(-6, -3) - seg(-3, -1)).clip(-3, 3)
    stop = (seg(-1, 0) - seg(-3, -1)).clip(-3, 3)
    middle = (seg(-7, -4) - seg(-4, -1)).clip(-3, 3)
    paceadj = gap + 0.5 * (pace - 0.5) * (stop - accel).clip(-2, 2)
    # Use other runners' records BEFORE each past race to estimate competition quality.
    priorform = hist(form, 3).mean(1)
    oldprice = hist(logp, 3).mean(1)
    rivals = agg(priorform, r)
    power = (rivals + gap).clip(-4, 6)
    surprise = power - priorform
    fieldprice = logp - agg(logp, r)
    opponent = agg(oldprice, r) - oldprice
    front = hist(early, 4).mean(1)
    distance = hist(d)
    surface = hist(s)
    similar = (surface.eq(s, axis=0)) * np.exp(-distance.sub(d, axis=0).abs() / 380)
    recent = np.array([1, 0.8, 0.65, 0.5, 0.4])
    w = (similar + 0.1) * recent
    for key, value in [
        ("speed", speed),
        ("form", form),
        ("early", early),
        ("kick", kick),
        ("back", back),
        ("price", fieldprice),
        ("power", power),
        ("pace", pace),
        ("weight", h.weight.where(h.weight.between(300, 700))),
        ("lead", h.c4.eq(1).astype(float)),
        ("opp", opponent),
        ("change", surprise),
        ("pa", paceadj),
        ("late", rank - turn),
        ("bias", corrected - speed),
    ]:
        v = hist(value)
        z = (w * v).sum(1) / (w.where(v.notna()).sum(1).replace(0, np.nan))
        out[key] = v[0]
        out[key + "Mean"] = z
        out[key + "Best"] = v.max(1)
        if key in ["speed", "form", "early", "price", "power", "back", "pa", "pace"]:
            out[key + "Prior"] = v[1]
            out[key + "Trend"] = v[0] - v.iloc[:, 1:].mean(1)
            out[key + "Rank"] = z.groupby(r, sort=False).rank(ascending=False, pct=True)
            out[key + "Gap"] = z - agg(z, r)
    for key, value in [
        ("accel", accel),
        ("stop", stop),
        ("mid", middle),
        ("speedDay", track),
        ("race", agg(speed, r) - grade),
        ("tempo", tempo),
        ("changePress", press),
        ("rail", bias),
        ("rivals", rivals),
        ("sustain", turn - pace),
        ("carry", load),
        ("cond", h.going),
        ("adv", early + kick),
        ("slow", later),
        ("stride", pace * stop),
        ("grad", grade),
        ("kickgain", kick * turn),
        ("opp", agg(priorform, r)),
        ("inside", side * bias),
    ]:
        out["prior" + key] = lag(value)
    # subsequent performances by former opponents, strictly before target date
    pr = lag(r, fill=0).astype("int64")
    for tag, val in [
        ("x", gap),
        ("s", form),
        ("p", logp),
        ("w", (h.pos == 1).astype(float)),
        ("surprise", surprise),
        ("n", x.astype(float)),
    ]:
        val = val.where(x)
        cnt = daily(val.notna().astype(float), pr, day)
        tot = daily(val, pr, day)
        out["next" + tag] = tot if tag == "n" else tot / cnt.replace(0, np.nan)
    out["match"] = similar.sum(1)
    out["front"] = front - agg(front, r, "max")
    out["frontAdv"] = front - agg(front, r)
    out["frontN"] = agg((front > 0.6).astype(float), r, "sum")
    out["frontGate"] = front * gate
    out["insideSpeed"] = front.groupby(r, sort=False).cummax() - front
    out["frontTurn"] = front * lag(turn)
    out["formstd"] = hist(form).std(1)
    out["formCarry"] = out["formMean"] - (h.K - 55) * 0.065
    out["formVs"] = out["formCarry"] - agg(out["formCarry"], r)
    out["ageProgress"] = h.age + mon / 12
    # Past course/pace advantages, conditioned on distance and interaction.
    for key, k in [
        ("course", g),
        ("type", s * 100 + d // 400),
        ("meet", h.venue * 10000 + s * 1000 + mon),
    ]:
        for name, v in [("pace", pace - 0.5), ("gate", side), ("finish", kick)]:
            adv = norm(v * gap, k, 120)
            out[key + name] = adv
            out[key + name + "Effect"] = adv * (
                {"pace": out["paceMean"], "gate": gate, "finish": out["kickMean"]}[name]
                - 0.5
            )
    frame = pd.DataFrame({"f_" + k: v.astype("float32") for k, v in out.items()})
    frame = pd.concat([h[["rid", "u", "yr"]], frame], axis=1)
    frame = frame[frame.yr >= lo].reset_index(drop=True)
    msg(lo, len(frame), frame.shape[1], frame.f_formMean.notna().mean())
    return frame


def main():
    races = pd.concat(read(R, "races", "data_kubun lap_times_sec")).drop_duplicates()
    frames = []
    for lo in range(2012, 2027, 3):
        check(5)
        frames.append(build(lo, lo + 2, races))
        gc.collect()
    pd.concat(frames, ignore_index=True).to_parquet(D / "form.pq", index=False)
