"""モデルの採用・戻し。使い方: nn_model.py show | list | adopt <id> --reason "..." [--force] | rollback [--force]"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_lib as LL  # noqa: E402

REPO = Path(__file__).resolve().parents[3]


def default_ftp_final_record() -> dict:
    """既定モデル ftp_final の model.json の雛形。T は select_rule から一度だけ計算して固定値で書く（data/ を読む）。"""
    import select_rule as SR
    return {
        "id": "ftp_final",
        "seeds": [0, 1, 2],
        "weights": {str(k): f"data/ml/explore/nn/runs/ftp_final/seed{k}_global.pt" for k in (0, 1, 2)},
        "ref_2025": {str(k): f"data/ml/live/models/ftp_final/ref2025_seed{k}.parquet" for k in (0, 1, 2)},
        "drops": list(LL.PREDAY_DROP),
        # 調教の重複除去（make_date 以外の生の全列で判定）。基の版は 2019〜2025 年に重複が無く、除いても 2025 年の
        # 健全性は 3 種とも |差| 0（2026-12-12、build 20261212T073600Z で確認）。以前の「除くと 2025 の健全性が 0 に
        # ならない（|差| 6.7e-3）」は、使う列だけで判定して別々の調教を消していた誤りによる（最終レビュー I-4）
        "dedupe": True,
        "t_main": SR.saved_rule("wfp")["T"],
        "t_sub": SR.thresholds("wfp")[2.10],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base": None,
        "fit_range": None,
        "note": "前日条件（馬体重・当日の馬場状態の16列なし）。学習 2014〜2023 / ES 2024。"
                "調教の重複除去あり（2025 年の健全性 |差| 0 を確認）",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=REPO / "data" / "ml" / "live")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show")
    sub.add_parser("list")
    a = sub.add_parser("adopt")
    a.add_argument("id")
    a.add_argument("--reason", required=True)
    a.add_argument("--force", action="store_true")
    r = sub.add_parser("rollback")
    r.add_argument("--force", action="store_true", help="戻り先が smoke のモデルでも戻す")
    args = ap.parse_args(argv)
    root = args.root
    try:
        if args.cmd == "show":
            default = None if (root / "active.json").exists() else default_ftp_final_record()
            print(json.dumps(LL.active_model(root, default=default), ensure_ascii=False, indent=2))
        elif args.cmd == "list":
            cur = (json.loads((root / "active.json").read_text(encoding="utf-8"))["id"]
                   if (root / "active.json").exists() else None)
            for i in LL.list_models(root):
                print(("* " if i == cur else "  ") + i)
        elif args.cmd == "adopt":
            LL.adopt(root, args.id, args.reason, force=args.force)
            print(f"採用: {args.id}")
        else:
            print(f"戻した: {LL.rollback(root, force=args.force)}")
    except ValueError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
