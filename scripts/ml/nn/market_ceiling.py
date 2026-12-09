"""市場の基準（締切後の3連複オッズ）。全レースの平均的中数を比べる物差し: 3連複の確定オッズから市場の P(3着以内) を作り、市場の情報で選べる最善の3頭の期待的中数を測る（記述のみ）。

  python scripts/ml/nn/market_ceiling.py [YEAR]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3] / "data/market"


def marginals(years: list[str]) -> pd.DataFrame:
    """3連複の確定オッズから馬ごとの市場の P(3着以内)（race_id, umaban, m）。中央の10場だけ。"""
    ver = (ROOT / "CURRENT").read_text().strip()
    d = pd.read_csv(ROOT / "versions" / ver / "odds_sanrenpuku.csv.gz", dtype={"race_id": str, "combination": str},
                    usecols=["race_id", "combination", "odds"])
    d = d[d["race_id"].str[:4].isin(years) & d["race_id"].str[8:10].isin([f"{i:02d}" for i in range(1, 11)])]
    d["odds"] = pd.to_numeric(d["odds"], errors="coerce")
    d = d[d["odds"] > 0]
    d["p"] = 1 / d["odds"]
    d["p"] /= d.groupby("race_id")["p"].transform("sum")
    h = d.assign(umaban=d["combination"].str.split("-")).explode("umaban")
    return h.groupby(["race_id", "umaban"])["p"].sum().rename("m").reset_index()


def main():
    year = sys.argv[1] if len(sys.argv) > 1 else "2025"
    ver = (ROOT / "CURRENT").read_text().strip()
    d = pd.read_csv(ROOT / "versions" / ver / "odds_sanrenpuku.csv.gz", dtype={"race_id": str, "combination": str},
                    usecols=["race_id", "combination", "odds"])
    d = d[d["race_id"].str[:4] == year]
    d = d[d["race_id"].str[8:10].isin([f"{i:02d}" for i in range(1, 11)])]          # 中央の10場
    flat = set(pd.read_parquet(Path(__file__).resolve().parents[3] / "data/ml/explore/nn/rows.parquet", columns=["race_id"])["race_id"])
    d = d[d["race_id"].isin(flat)]                                                    # NN の表にあるレース（平地）だけ。障害戦を除く
    d["odds"] = pd.to_numeric(d["odds"], errors="coerce")
    d = d[d["odds"] > 0]
    d["p"] = 1 / d["odds"]
    d["p"] /= d.groupby("race_id")["p"].transform("sum")
    pay = pd.read_csv(ROOT / "versions" / ver / "payouts.csv", dtype={"race_id": str, "combination": str},
                      usecols=["race_id", "bet_type", "combination"])
    pay = pay[pay["bet_type"] == "sanrenpuku"]
    one = pay.groupby("race_id").size()
    win = pay[pay["race_id"].isin(one[one == 1].index)].set_index("race_id")["combination"]   # 同着で組が複数のレースは除く
    h = d.assign(h=d["combination"].str.split("-")).explode("h")
    m = h.groupby(["race_id", "h"])["p"].sum().rename("m").reset_index()               # 馬ごとの P(3着以内)
    m = m.sort_values(["race_id", "m"], ascending=[True, False])
    top = m[m.groupby("race_id").cumcount() < 3]
    e = top.groupby("race_id")["m"].sum().rename("eh")
    top = top[top["race_id"].isin(win.index)]
    top["hit"] = [hh in set(win[r].split("-")) for r, hh in zip(top["race_id"], top["h"])]
    res = pd.DataFrame({"eh": e}).join(top.groupby("race_id")["hit"].sum().rename("hits"), how="inner")
    res["fs"] = m.groupby("race_id").size().reindex(res.index)
    print(f"{year}: {len(res)}R  市場の最善3頭の期待的中 {res['eh'].mean():.3f}  実際 {res['hits'].mean():.3f}  "
          f"P(3着以内) の合計の平均 {m.groupby('race_id')['m'].sum().mean():.3f}")
    print("期待的中の分布（分位）", res["eh"].quantile([0.5, 0.75, 0.9, 0.95, 0.99]).round(3).to_dict(), "最大", round(res["eh"].max(), 3))
    for t in [1.8, 1.9, 2.0, 2.1, 2.2]:
        s = res[res["eh"] >= t]
        print(f"  期待 ≥ {t:.1f}: {len(s)}R（{len(s)/len(res):.1%}）実際 {s['hits'].mean():.3f}")
    # 較正: 期待の区間ごとの実際
    res["bin"] = pd.cut(res["eh"], [0, 1.2, 1.4, 1.6, 1.8, 2.0, 3.1])
    print(res.groupby("bin", observed=True).agg(n=("hits", "size"), eh=("eh", "mean"), hits=("hits", "mean")).round(3).to_string())
    # 全レースで平均 2.0 に要るもの: 各レースの最善の期待が平均 2.0 になるには、どれだけ情報が要るか（目安として表示だけ）
    print(f"頭数の平均 {res['fs'].mean():.1f}  偶然（9/頭数 の平均）{(9 / res['fs']).mean():.3f}")


if __name__ == "__main__":
    main()