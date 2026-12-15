"""python -m scripts.ml.nn.preday_mix --help"""

import argparse
import gc
import os
from pathlib import Path


def prepare():
    from ..preday_value import data, features
    from . import (
        burst,
        closing,
        extra,
        flow,
        form,
        frames,
        history,
        market,
        tote,
        workouts,
    )
    from .runtime import D, check, msg

    check()
    data.prepare(D)
    for lo in range(2010, 2027, 4):
        check(5)
        features.block(D, lo)
        gc.collect()
    for module in [
        market,
        closing,
        tote,
        extra,
        workouts,
        form,
        history,
        flow,
        burst,
        frames,
    ]:
        check()
        msg(module.__name__)
        module.main()
        gc.collect()
    (D / "prepared").touch()


def train(year):
    from . import bracket, hybrid, sequence
    from .runtime import D
    from .train import gpu

    if not (D / "prepared").exists():
        raise ValueError("先に prepare を実行してください")
    gpu()
    bracket.main(str(year))
    for key, span in [("oatf", 6), ("oatf", 10), ("oatfl", 6)]:
        sequence.main(key, str(year), span=span)
    hybrid.one(year)


def main():
    p = argparse.ArgumentParser(description="前日枠連・3連単の固定ルールの再計算")
    p.add_argument("--work", type=Path, default=Path("data/ml/explore/nn/preday_mix"))
    subs = p.add_subparsers(dest="step", required=True)
    subs.add_parser("prepare", help="元データから入力と教師を作る")
    subs.add_parser("audit", help="2026年の初日と最終日で当日以降の参照を検査する")
    for step in ["train", "pick", "evaluate"]:
        sub = subs.add_parser(step)
        sub.add_argument("year", type=int, choices=(2022, 2024, 2026))
        if step == "evaluate":
            sub.add_argument("--sha256", required=True)
    args = p.parse_args()
    for k in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[k] = "2"
    args.work.mkdir(parents=True, exist_ok=True)
    os.environ["PREDAY_MIX_WORK"] = str(args.work)
    if args.step == "prepare":
        if (args.work / "prepared").exists() or any(args.work.glob("picks*.csv")):
            p.error("作成済みです。別の --work を指定してください")
        prepare()
        return
    if args.step == "audit":
        from .audit import run

        run()
        return
    path = args.work / f"picks{args.year}.csv"
    if args.step == "evaluate":
        from .evaluation import evaluate

        evaluate(args.work, args.year, args.sha256)
        return
    if path.exists():
        p.error("確定済みの買い目です。別の --work を指定してください")
    if args.step == "train":
        train(args.year)
        return
    from ..preday_value.policy import digest
    from .policy import predict

    z = predict(args.year)
    z.to_csv(path, index=False, lineterminator="\n", mode="x")
    print(path, len(z), int(z.units.sum()), digest(path))


if __name__ == "__main__":
    main()
