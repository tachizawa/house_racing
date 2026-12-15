"""python -m scripts.ml.nn.preday_value --help"""

import argparse
import gc
import os
from pathlib import Path

PERIODS = {2012: 2015, 2016: 2018, 2019: 2022, 2026: 2026}


def main():
    parser = argparse.ArgumentParser(description="前日単勝の固定した評価手順")
    parser.add_argument(
        "--work", type=Path, default=Path("data/ml/explore/nn/preday_value")
    )
    commands = parser.add_subparsers(dest="step", required=True)
    commands.add_parser("prepare", help="全登録馬と過去走の特徴量を作る")
    for step in ("train", "pick", "evaluate"):
        sub = commands.add_parser(step)
        sub.add_argument("start", type=int, choices=PERIODS)
        if step == "evaluate":
            sub.add_argument("--sha256", required=True)
    args = parser.parse_args()
    folder = args.work
    folder.mkdir(parents=True, exist_ok=True)
    for key in (
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "2"
    from . import data, features, policy

    if args.step == "prepare":
        data.prepare(folder)
        for lo in range(1990, 2027, 4):
            features.block(folder, lo)
            gc.collect()
        return
    year = args.start
    picks = folder / f"picks{year}.csv"
    if args.step == "train":
        if picks.exists():
            parser.error(
                "買い目が確定した作業先です。再現実験には別の --work を指定してください"
            )
        from .network import fit

        fit(folder, year, PERIODS[year])
    elif args.step == "pick":
        frame = policy.tickets(policy.ensemble(folder, year))
        frame.to_csv(picks, mode="x", index=False, lineterminator="\n")
        print(year, len(frame), int(frame.units.sum()), policy.digest(picks))
    else:
        policy.evaluate(folder, year, args.sha256)


if __name__ == "__main__":
    main()
