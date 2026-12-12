"""日付を指定して、まだ走っていないレースの予想（NN の選択規則）を出す。

    .venv\\Scripts\\python.exe scripts/ml/nn/nn_picks.py --date 2026-12-13 [--rebuild] [--no-dedupe] [--build DIR]

保存済みの予想（data/ml/live/picks/<YYYYMMDD>/latest）があり --rebuild が無ければ、それを表示するだけ。
終了コード: 0 正常（該当なし・開催なしを含む）、1 取り込みの失敗、2 検査の失敗。
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_lib as LL  # noqa: E402

LIVE = Path(__file__).resolve().parents[3] / "data" / "ml" / "live"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", required=True, help="開催日 YYYY-MM-DD")
    ap.add_argument("--rebuild", action="store_true", help="保存済みがあっても取り込み・予測をやり直す")
    ap.add_argument("--no-dedupe", action="store_true",
                    help="調教の重複を除かない（既定はモデルの model.json の dedupe。無ければ除く）")
    ap.add_argument("--build", type=Path, default=None, help="使う build のディレクトリ（取り込みを省く）")
    ap.add_argument("--root", type=Path, default=LIVE)
    a = ap.parse_args(argv)
    try:
        date.fromisoformat(a.date)
    except ValueError:
        ap.error(f"--date は YYYY-MM-DD: {a.date}")
    if not a.rebuild:
        md = LL.latest_markdown(a.root / "picks", a.date)
        if md is not None:
            print(md)
            return 0
    import live_predict as LP
    import nn_model
    model = LL.active_model(a.root, default=None if (a.root / "active.json").exists()
                            else nn_model.default_ftp_final_record())
    try:
        if a.build is not None:
            build_dir = a.build
        else:
            import live_build
            build_dir = live_build.build(a.date, dedupe=False if a.no_dedupe else bool(model.get('dedupe', True)))
    except Exception as e:   # BuildError など
        print(f"取り込みの失敗: {e}", file=sys.stderr)
        return 1
    try:
        res = LP.predict_day(build_dir, a.date, model)
    except LP.CheckFailed as e:
        print(f"検査の失敗: {e}", file=sys.stderr)
        return 2
    path = LL.save(a.root / "picks", res)
    print(LL.render(res))
    print(f"保存: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
