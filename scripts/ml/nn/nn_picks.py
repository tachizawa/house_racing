"""日付を指定して、まだ走っていないレースの予想（NN の選択規則）を出す。

    .venv\\Scripts\\python.exe scripts/ml/nn/nn_picks.py --date 2026-12-13 [--rebuild] [--no-dedupe] [--build DIR]

保存済みの予想（data/ml/live/picks/<YYYYMMDD>/latest）があり --rebuild が無ければ、それを表示するだけ。
ただし保存の状態が ok で、モデル・T・調教の重複除去が採用中のモデルと同じときだけ（違えばやり直す）。
--rebuild は保存済みの予想も build も使わず、取り込み（当日の取消 0B14 を含む）からやり直す。
--build DIR は作成済みの build から予測する（保存済みの予想は使わない。日付・重複除去が合わない build は拒む。
--rebuild とは一緒に使えない）。
終了コード: 0 正常（該当なし・開催なしを含む）、1 取り込みの失敗・引数の誤り、2 検査の失敗。
標準出力: 予想の Markdown 本文と、最後に「保存: <.json のパス>」（同じ名前の .md が隣にある）。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_lib as LL  # noqa: E402

LIVE = Path(__file__).resolve().parents[3] / "data" / "ml" / "live"


def reuse_mismatch(saved: dict | None, model: dict, dedupe: bool) -> str | None:
    """保存済みの予想を使えない理由。使えるなら None。
    status が ok で、モデル・T（主・副）・調教の重複除去が今の採用中と同じときだけ使う。"""
    if saved is None:
        return "保存なし"
    if saved.get("status") != "ok":
        return f"状態が {saved.get('status')!r}"
    for key, now in (("model_id", model.get("id")), ("t_main", model.get("t_main")),
                     ("t_sub", model.get("t_sub")), ("dedupe", dedupe)):
        if key not in saved or saved[key] != now:
            return f"{key} が違う（保存 {saved.get(key)!r} / 今 {now!r}）"
    return None


def build_mismatch(bj: dict, day: str, dedupe: bool) -> str | None:
    """build.json が依頼の日付・重複除去と合わない理由。合えば None。"""
    if bj.get("date") != day:
        return f"build の日付が違う（build {bj.get('date')!r} / 依頼 {day!r}）"
    if bool(bj.get("dedupe")) != dedupe:
        return f"build の重複除去が違う（build {bj.get('dedupe')!r} / 今 {dedupe!r}）"
    return None


class _Parser(argparse.ArgumentParser):
    """引数の誤りを終了コード 1 にする（argparse の既定の 2 は「検査の失敗」と区別できない）。"""

    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"引数の誤り: {message}", file=sys.stderr)
        raise SystemExit(1)


def main(argv=None) -> int:
    ap = _Parser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", required=True, help="開催日 YYYY-MM-DD")
    ap.add_argument("--rebuild", action="store_true",
                    help="保存済みの予想も build も使わず、取り込み（当日の取消を含む）・予測をやり直す")
    ap.add_argument("--no-dedupe", action="store_true",
                    help="調教の重複を除かない（既定は採用中のモデルの model.json の dedupe。キーが無ければ除く）")
    ap.add_argument("--build", type=Path, default=None, help="使う build のディレクトリ（取り込みを省く）")
    ap.add_argument("--root", type=Path, default=LIVE)
    a = ap.parse_args(argv)
    try:
        a.date = date.fromisoformat(a.date).isoformat()   # 20261213 なども受けるので YYYY-MM-DD にそろえる
    except ValueError:
        ap.error(f"--date は YYYY-MM-DD: {a.date}")
    if a.rebuild and a.build is not None:
        ap.error("--rebuild と --build は一緒に使えない（--rebuild は build を取り直す）")
    import nn_model
    model = LL.active_model(a.root, default=None if (a.root / "active.json").exists()
                            else nn_model.default_ftp_final_record())
    dedupe = False if a.no_dedupe else bool(model.get("dedupe", True))
    if not a.rebuild and a.build is None:      # --build は指定の build から予測する（保存を使わない）
        saved = LL.load_latest(a.root / "picks", a.date)
        why = reuse_mismatch(saved, model, dedupe)
        if saved is not None and why is None:
            print(LL.latest_markdown(a.root / "picks", a.date))
            return 0
        if saved is not None:
            print(f"保存済みの予想を使わない（{why}）。取り込みと予測をやり直す")
    import live_predict as LP
    try:
        if a.build is not None:
            build_dir = a.build
        else:
            import live_build
            # --rebuild は build も取り直す（当日朝の取消 0B14 を新しく読む）
            build_dir = live_build.build(a.date, dedupe=dedupe, reuse=not a.rebuild)
    except Exception as e:   # BuildError など
        print(f"取り込みの失敗: {e}", file=sys.stderr)
        return 1
    try:
        bj = json.loads((Path(build_dir) / "build.json").read_text(encoding="utf-8"))
        if bj.get("status") != "complete":
            raise ValueError(f"build が完成していない（status={bj.get('status')}）")
        why = build_mismatch(bj, a.date, dedupe) if a.build is not None else None   # build() は合うものを返す
        if why:
            raise ValueError(why)
    except Exception as e:
        print(f"取り込みの失敗: {build_dir}: {e}", file=sys.stderr)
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
