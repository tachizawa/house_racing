"""2026年に選ぶ規則で選ばれたレースの概要（学習なし。check_2026.py と同じ予測・閾値）。

  python scripts/ml/nn/profile_2026.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_2026 as C  # noqa: E402

JYO = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京", "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}
GRADE = {0: "新馬", 1: "未勝利", 2: "1勝", 3: "2勝", 4: "3勝", 5: "OP・L", 6: "G3", 7: "G2", 8: "G1"}


def info(table):
    r = pd.read_parquet(table / "rows.parquet", columns=["race_id", "track_kind", "kyori_m", "field_size"])
    return r.groupby("race_id").first()


def main():
    pre, t12, t5 = C.RULES["馬体重あり"]
    d = pd.concat([C.load(C.NN, f"runs/{pre}_final/seed[0-2]_global_2026"),
                   C.load(C.NN, f"runs/{pre}_final/seed[0-2]_global_late"),
                   C.load(C.FWD, f"runs/fwd_{pre}_final/seed[0-2]_global_fwd")])
    inf = pd.concat([info(C.NN), info(C.FWD)])
    inf = inf[~inf.index.duplicated()]
    d = d.join(inf, how="left")
    d["grade"] = d["gt"].map(GRADE)
    d["venue"] = d["jyo"].map(JYO)
    d["surface"] = d["track_kind"].astype(str)
    weeks = d["date"].dt.to_period("W").nunique()
    print(f"2026年 全 {len(d)}R、{weeks}週（開催のある週）。全レースの的中 {d['hits'].mean():.3f}")
    for name, t in [("約12%", t12), ("約5%", t5)]:
        s = d[d["eh_n"] >= t]
        print(f"\n== 規則 {name}（eh_n ≥ {t:.4f}）: {len(s)}R（{len(s) / len(d):.1%}）、1週あたり {len(s) / weeks:.1f}R、的中 {s['hits'].mean():.3f}")
        hc = s["hits"].value_counts().sort_index(ascending=False)
        print("  的中の内訳: " + " ".join(f"{int(k)}頭 {v}R（{v / len(s):.0%}）" for k, v in hc.items()))
        print(f"  頭数: 平均 {s['fs'].mean():.1f}（全レース {d['fs'].mean():.1f}）、" +
              " ".join(f"{a}〜{b}頭 {((s['fs'] >= a) & (s['fs'] <= b)).sum()}R" for a, b in [(5, 8), (9, 12), (13, 15), (16, 18)]))
        for col, order in [("grade", list(GRADE.values())), ("surface", None), ("venue", list(JYO.values()))]:
            g = s.groupby(col)["hits"].agg(["size", "mean"])
            all_n = d.groupby(col).size()
            if order:
                g = g.reindex([o for o in order if o in g.index])
            print(f"  {col}: " + "、".join(f"{k} {int(r['size'])}R（全体の {r['size'] / all_n[k]:.0%}）{r['mean']:.2f}" for k, r in g.iterrows()))
        dist = pd.cut(s["kyori_m"], [0, 1400, 1800, 2200, 4000], labels=["〜1400m", "1500〜1800m", "1900〜2200m", "2300m〜"])
        print("  距離: " + "、".join(f"{k} {v}R" for k, v in dist.value_counts().sort_index().items()))
        print(f"  eh_n: {s['eh_n'].min():.3f}〜{s['eh_n'].max():.3f}")
    s = d[d["eh_n"] >= t12].sort_values("date")
    print("\n== 例（約12%、11-02 以降の前向きの期間で選ばれたレース）")
    for rid, r in s[s["date"] >= "2026-11-02"].iterrows():
        print(f"  {r['date']:%m-%d} {r['venue']}{int(rid[-2:])}R {r['grade']} {r['surface']}{int(r['kyori_m'])}m {int(r['fs'])}頭 "
              f"eh_n {r['eh_n']:.2f} 的中 {int(r['hits'])}")


if __name__ == "__main__":
    main()
