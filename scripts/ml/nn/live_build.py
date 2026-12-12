"""日付を指定して、これから走るレースの予想に要る特徴量表と系列を作る（取り込みから最後まで）。

2026-12-09 の前向きの検証と同じ手順を、別の場所だけに書いて自動にしたもの。
  1. レース: update_data.py（option 1）→ 版を data/_40y/versions/<id>_live に複製
     （馬番 "00" の行を除き、出走取消・競走除外を速報系 AV で result_ijyo_cd に書く）
  2. 調教: dump_raw.py（SLOP・WOOD）→ update_data.py --kind training --from-raw
     → fwd_merge_training.py（cutoff 2026-11-01）
  3. データセット: build_dataset.py（data/ml/live/datasets）
  4. 特徴量表と系列: build_table.py・build_seq.py --no-var --name seq（出力 = build のディレクトリ）

出力: data/ml/live/builds/<build_id>/（build.json の status が "complete" のものだけが完成）。
data/_40y/CURRENT・data/training/CURRENT・data/ml/datasets/CURRENT は動かさない（各段の後に確かめる）。

    .venv\\Scripts\\python.exe scripts/ml/nn/live_build.py --date 2026-12-13 [--no-dedupe] [--no-reuse]
        [--race-version ID --training-version ID] [--prune] [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

LIVE = ROOT / "data/ml/live"
BUILDS = LIVE / "builds"
RACE_FETCH = LIVE / "race_fetch"
TRAINING_FETCH = LIVE / "training_fetch"
RAW_ROOT = LIVE / "raw"
LIVE_DATASETS = LIVE / "datasets"   # --ml-data-dir は ML の根（data/ml/live）。その下に datasets/<id> ができる
RACE_DIR = ROOT / "data/_40y"
TRAINING_DIR = ROOT / "data/training"
RACE_BASE = "20261018T155011Z"
TRAINING_BASE = "20261108T122115Z"
TRAINING_CUTOFF = "2026-11-01"
RACE_FROMDATE = "20261017000000"
TRAINING_FROMDATE = "20261101000000"
GUARDED = {"data/_40y/CURRENT": RACE_DIR / "CURRENT",
           "data/training/CURRENT": TRAINING_DIR / "CURRENT",
           "data/ml/datasets/CURRENT": ROOT / "data/ml/datasets/CURRENT"}
JST = timezone(timedelta(hours=9))
KEEP_BUILDS = 3
_BUILD_NAME = re.compile(r"^\d{8}T\d{6}Z(_nodedupe)?$")
_ENTRY_KUBUN = ("1", "2")    # 出馬表（結果のない行）のデータ区分


class BuildError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# 純粋な部分（テストする）
# ---------------------------------------------------------------------------
def build_name(build_id: str, dedupe: bool) -> str:
    return build_id if dedupe else f"{build_id}_nodedupe"


def rewrite_race_horses(src: Path, dst: Path, scratches: list[tuple[str, str, str]]) -> dict:
    """race_horses.csv を書き直す。馬番 "00" の行を除き、取消・除外を result_ijyo_cd に書く。

    scratches は (race_id, umaban, ijyo_cd)。書くのは出馬表の行（data_kubun 1/2）だけで、
    結果のある行には触らない。列の順・UTF-8・改行 LF は元（store.VersionWriter）と同じ。
    返す値: rows（書いた行数）・removed_umaban00・applied・unmatched（書かなかった組の一覧）・
    not_found（unmatched のうち、版のどの行（馬番 "00" の行を除く）にも無い組。結果のある行に当たった組は
    入らない）。not_found が対象日にあれば、取消が反映されないまま頭数・レース内の相対値が作られる
    （live_predict が止める）。
    """
    want = {(r, u): c for r, u, c in scratches}
    done: set[tuple[str, str]] = set()
    seen: set[tuple[str, str]] = set()
    removed = rows = 0
    with src.open("r", encoding="utf-8", newline="") as fin, \
            dst.open("w", encoding="utf-8", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout, lineterminator="\n")
        header = next(reader)
        for need in ("race_id", "umaban", "result_ijyo_cd", "data_kubun"):
            if need not in header:
                raise BuildError(f"{src} に列 {need} がありません")
        i_race, i_uma = header.index("race_id"), header.index("umaban")
        i_ijyo, i_kubun = header.index("result_ijyo_cd"), header.index("data_kubun")
        writer.writerow(header)
        for row in reader:
            if row[i_uma].strip() == "00":
                removed += 1
                continue
            key = (row[i_race], row[i_uma])
            if key in want:
                seen.add(key)
                if row[i_kubun] in _ENTRY_KUBUN:
                    row[i_ijyo] = want[key]
                    done.add(key)
            writer.writerow(row)
            rows += 1
    unmatched = sorted(k for k in want if k not in done)
    return {"rows": rows, "removed_umaban00": removed, "applied": len(done),
            "unmatched": [list(k) for k in unmatched],
            "not_found": [list(k) for k in unmatched if k not in seen]}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_live_version(src: Path, dst: Path, scratches: list[tuple[str, str, str]]) -> dict:
    """取り込んだ版 src を dst に複製する（race_horses.csv だけ書き直す）。

    dst は一時のディレクトリに作ってから名前を変える。manifest の version_id と
    race_horses.csv の行数・大きさ・sha256・SE の件数を合わせ、live_edit に何をしたかを残す。
    """
    if dst.exists():
        raise BuildError(f"{dst} は既にある")
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise BuildError(f"{src} の版は完成していない")
    tmp = dst.with_name(dst.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        for entry in manifest["files"]:
            name = entry["name"]
            if name == "race_horses.csv":
                continue
            shutil.copy2(src / name, tmp / name)
        stats = rewrite_race_horses(src / "race_horses.csv", tmp / "race_horses.csv", scratches)
        for entry in manifest["files"]:
            if entry["name"] == "race_horses.csv":
                entry["rows"] = stats["rows"]
                entry["bytes"] = (tmp / "race_horses.csv").stat().st_size
                entry["sha256"] = _sha256(tmp / "race_horses.csv")
        if "SE" in manifest.get("record_counts", {}):
            manifest["record_counts"]["SE"] = stats["rows"]
        manifest["live_edit"] = {
            "source_version": manifest["version_id"], "removed_umaban00": stats["removed_umaban00"],
            "scratches_applied": stats["applied"], "scratches_unmatched": stats["unmatched"],
            "scratches_not_found": stats["not_found"],
            "note": "馬番 00 の行を除き、出馬表の行の result_ijyo_cd に速報系 AV の取消・除外を書いた"}
        manifest["version_id"] = dst.name
        (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
        tmp.rename(dst)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return stats


def reuse_threshold(day: date) -> datetime:
    """前日 18:00（日本時間）。これより後に取った出馬表なら、それ以上は変わらないとみなす。"""
    return datetime(day.year, day.month, day.day, 18, 0, tzinfo=JST) - timedelta(days=1)


def find_reusable(builds_dir: Path, day: date, dedupe: bool) -> Path | None:
    """同じ日付・同じ dedupe の完成した build で、出馬表を取り始めた時刻 race_fetched_at が前日 18:00 より後の最新のもの。

    ``fetched_at`` は取消（0B14）を取った時刻で、出馬表の取得より後（調教の取り込みの後）なので判定に使わない。
    race_fetched_at の無い build・ピン留め（--race-version）で作った build・取消を取れなかった build は再利用しない。
    """
    if not builds_dir.is_dir():
        return None
    limit = reuse_threshold(day)
    best: tuple[datetime, Path] | None = None
    for path in builds_dir.iterdir():
        meta_path = path / "build.json"
        if not (path.is_dir() and meta_path.is_file()):
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            fetched = datetime.fromisoformat(meta["race_fetched_at"])
        except (ValueError, KeyError, TypeError, OSError):
            continue
        if fetched.tzinfo is None:
            continue
        if (meta.get("status") != "complete" or meta.get("date") != day.isoformat()
                or bool(meta.get("dedupe")) != dedupe or meta.get("pinned")
                or not meta.get("scratches_fetched") or fetched <= limit):
            continue
        if best is None or fetched > best[0]:
            best = (fetched, path)
    return best[1] if best else None


def select_prune(names: list[str], keep: int = KEEP_BUILDS) -> list[str]:
    """消す build の名前。build_id（取り込み時刻）の新しい順に keep 個を残し、残りを返す。
    名前の形が build のものでないものは対象にしない。"""
    cand = sorted((n for n in names if _BUILD_NAME.match(n)), key=lambda n: n[:16], reverse=True)
    return cand[keep:]


def prune(builds_dir: Path, keep: int = KEEP_BUILDS) -> list[str]:
    """builds_dir の直下の古い build だけを消す。builds_dir の外には触れない。"""
    root = builds_dir.resolve()
    if root.name != "builds" or not root.is_dir():
        raise BuildError(f"prune の対象 {builds_dir} が builds ディレクトリではない")
    gone = []
    for name in select_prune([p.name for p in root.iterdir() if p.is_dir()], keep):
        target = (root / name).resolve()
        if target.parent != root:
            raise BuildError(f"{target} は {root} の直下ではない")
        shutil.rmtree(target)
        gone.append(name)
    return gone


# ---------------------------------------------------------------------------
# 段の定義
# ---------------------------------------------------------------------------
PY = sys.executable


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(p)


def stage_commands(ctx: dict) -> list[dict]:
    """各段のコマンドと環境変数。ctx に無い値は <名前> のまま表示される（--dry-run）。"""
    c = lambda k: ctx.get(k, f"<{k}>")   # noqa: E731
    table_env = {"KEIBA_NN_OUT": rel(ctx["build_dir"]), "KEIBA_ML_DIR": rel(LIVE),
                 "KEIBA_SEQ_DS": f"{rel(LIVE_DATASETS)}/{c('dataset_id')}/runners.parquet",
                 "KEIBA_TRAINING_VERSION": c("training_version"),
                 "KEIBA_TRAINING_DEDUPE": "1" if ctx["dedupe"] else "0"}
    race_versions = [RACE_BASE, c("race_version")]
    stages: list[dict] = []
    if not ctx.get("pinned"):
        stages += [
            {"name": "fetch_race", "cmd": [PY, "scripts/update_data.py", "--kind", "race", "--fromdate",
                                            RACE_FROMDATE, "--option", "1", "--data-dir", rel(RACE_FETCH)]},
            {"name": "dump_slop", "cmd": [PY, "scripts/dump_raw.py", "--dataspec", "SLOP", "--fromdate",
                                          TRAINING_FROMDATE, "--option", "1", "--out-root", rel(RAW_ROOT)]},
            {"name": "dump_wood", "cmd": [PY, "scripts/dump_raw.py", "--dataspec", "WOOD", "--fromdate",
                                          TRAINING_FROMDATE, "--option", "1", "--out-root", rel(RAW_ROOT)]},
            {"name": "fetch_training", "cmd": [PY, "scripts/update_data.py", "--kind", "training",
                                               "--from-raw", c("slop_raw"), "--from-raw", c("wood_raw"),
                                               "--data-dir", rel(TRAINING_FETCH)]},
            {"name": "merge_training", "cmd": [PY, "scripts/ml/nn/fwd_merge_training.py",
                                               f"data/training/versions/{TRAINING_BASE}",
                                               f"{rel(TRAINING_FETCH)}/versions/{c('training_fetch_version')}",
                                               c("training_version"), "--cutoff", TRAINING_CUTOFF]},
            {"name": "scratches_and_copy",
             "cmd": ["(in-process)", f"fetch_scratches({ctx['day'].strftime('%Y%m%d')})",
                     f"-> copy {rel(RACE_FETCH)}/versions/{c('race_fetch_version')} to "
                     f"data/_40y/versions/{c('race_version')} (umaban 00 removed, scratches written)"]},
        ]
    stages += [
        {"name": "build_dataset", "cmd": [PY, "scripts/ml/build_dataset.py", "--race-data-dir", rel(RACE_DIR),
                                           *[a for v in race_versions for a in ("--race-version", v)],
                                           "--ml-data-dir", rel(LIVE), "--dataset-id", c("dataset_id")]},
        {"name": "build_table", "cmd": [PY, "scripts/ml/nn/build_table.py"], "env": table_env},
        {"name": "build_seq", "cmd": [PY, "scripts/ml/nn/build_seq.py", "--no-var", "--name", "seq"],
         "env": table_env},
    ]
    return stages


# ---------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------
def read_current() -> dict[str, str | None]:
    return {k: (p.read_text(encoding="utf-8") if p.exists() else None) for k, p in GUARDED.items()}


class Builder:
    def __init__(self, day: date, *, dedupe: bool, race_version: str | None,
                 training_version: str | None):
        self.day = day
        self.dedupe = dedupe
        self.pinned = race_version is not None
        self.build_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.dir = BUILDS / build_name(self.build_id, dedupe)
        self.ctx: dict = {"build_dir": self.dir, "dedupe": dedupe, "day": day, "pinned": self.pinned,
                          "dataset_id": self.build_id}
        if self.pinned:
            self.ctx["race_version"] = race_version
            self.ctx["training_version"] = training_version
        else:
            self.ctx["training_version"] = f"{build_name(self.build_id, dedupe)}_merged"
        self.meta: dict = {"build_id": build_name(self.build_id, dedupe), "date": day.isoformat(),
                           "status": "running", "dedupe": dedupe, "pinned": self.pinned,
                           "started_at": datetime.now(JST).isoformat(timespec="seconds"),
                           "race_base_version": RACE_BASE, "training_base_version": TRAINING_BASE,
                           "table_dir": str(self.dir), "stages": {}}
        self.before = read_current()

    # -- 記録 --
    def save(self) -> None:
        tmp = self.dir / "build.json.tmp"
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self.dir / "build.json")

    def guard(self, stage: str) -> None:
        now = read_current()
        if now != self.before:
            changed = [k for k in now if now[k] != self.before[k]]
            raise BuildError(f"{stage} の後に CURRENT が変わった: {changed}（中止）")

    def run(self, spec: dict) -> str:
        name = spec["name"]
        # 調教の重複除去は load_workouts の既定（未設定 = 除かない）に頼らず、全段で build の dedupe を明示する
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", **spec.get("env", {}),
               "KEIBA_TRAINING_DEDUPE": "1" if self.dedupe else "0"}
        log = self.dir / f"{name}.out"
        t0 = time.time()
        with log.open("w", encoding="utf-8") as fh:
            fh.write("$ " + " ".join(spec["cmd"]) + "\n")
            fh.flush()
            code = subprocess.run(spec["cmd"], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        self.meta["stages"][name] = round(time.time() - t0, 1)
        self.save()
        if code != 0:
            raise BuildError(f"{name} が終了コード {code} で失敗した（{log}）")
        self.guard(name)
        return log.read_text(encoding="utf-8", errors="replace")

    def timed(self, name: str, fn):
        t0 = time.time()
        try:
            return fn()
        finally:
            self.meta["stages"][name] = round(time.time() - t0, 1)
            self.save()

    # -- 本体 --
    def execute(self) -> Path:
        self.dir.mkdir(parents=True, exist_ok=False)
        self.save()
        try:
            self._execute()
        except BaseException as error:   # KeyboardInterrupt も failed を記録して再送出する
            self.meta["status"] = "failed"
            self.meta["error"] = f"{type(error).__name__}: {error}"
            self.meta["finished_at"] = datetime.now(JST).isoformat(timespec="seconds")
            self.save()
            raise
        return self.dir

    def _execute(self) -> None:
        stages = {s["name"]: s for s in stage_commands(self.ctx)}
        ctx = self.ctx
        if not self.pinned:
            # 出馬表の時点。取り始めの時刻なので、実際の取得はこれより後（再利用の判定には安全側）
            self.meta["race_fetched_at"] = datetime.now(JST).isoformat(timespec="seconds")
            out = self.run(stages["fetch_race"])
            ctx["race_fetch_version"] = _find(r"version_id:\s*(\S+)", out, "race の version_id")
            ctx["race_version"] = f"{ctx['race_fetch_version']}_live"
            self.meta["race_fetch_version"] = ctx["race_fetch_version"]
            raws = {}
            for spec_name, key in (("dump_slop", "SLOP"), ("dump_wood", "WOOD")):
                before = set(RAW_ROOT.glob(f"*_{key}")) if RAW_ROOT.exists() else set()
                self.run(stages[spec_name])
                new = sorted(set(RAW_ROOT.glob(f"*_{key}")) - before)
                if len(new) != 1:
                    raise BuildError(f"{key} の生レコードのディレクトリが特定できない: {new}")
                raws[key] = new[0]
            ctx["slop_raw"], ctx["wood_raw"] = rel(raws["SLOP"]), rel(raws["WOOD"])
            self.meta["raw"] = {"SLOP": ctx["slop_raw"], "WOOD": ctx["wood_raw"]}
            stages = {s["name"]: s for s in stage_commands(ctx)}
            out = self.run(stages["fetch_training"])
            ctx["training_fetch_version"] = _find(r"version_id:\s*(\S+)", out, "調教の version_id")
            self.meta["training_fetch_version"] = ctx["training_fetch_version"]
            stages = {s["name"]: s for s in stage_commands(ctx)}
            self.run(stages["merge_training"])
            self.timed("scratches_and_copy", self._scratches_and_copy)
            self.guard("scratches_and_copy")
        else:
            manifest = json.loads((RACE_DIR / "versions" / ctx["race_version"] / "manifest.json")
                                  .read_text(encoding="utf-8"))
            self.meta["fetched_at"] = manifest.get("fetched_at")
            # ピン留めでは取消を適用しない。後の読み手が KeyError にならないよう null を明示する
            self.meta["scratches_fetched"] = None
            self.meta["scratches_count"] = None
            self.meta["scratches_unmatched"] = None
            self.meta["scratches_not_found"] = None
            for need in (RACE_DIR / "versions" / ctx["race_version"] / "manifest.json",
                         TRAINING_DIR / "versions" / ctx["training_version"] / "manifest.json"):
                if not need.exists():
                    raise BuildError(f"{need} がない")
        self.meta["race_version"] = ctx["race_version"]
        self.meta["training_version"] = ctx["training_version"]
        self.meta["dataset_id"] = ctx["dataset_id"]
        self.save()

        stages = {s["name"]: s for s in stage_commands(ctx)}
        self.run(stages["build_dataset"])
        self.run(stages["build_table"])
        self.run(stages["build_seq"])
        self._verify()
        self.meta["status"] = "complete"
        self.meta["finished_at"] = datetime.now(JST).isoformat(timespec="seconds")
        self.guard("complete")
        self.save()

    def _scratches_and_copy(self) -> None:
        from keiba.ingest.scratches import fetch_scratches
        ctx = self.ctx
        day8 = self.day.strftime("%Y%m%d")
        scratches: list[tuple[str, str, str]] = []
        try:
            df = fetch_scratches(day8)
            scratches = [(str(r), str(u), str(c)) for r, u, c in
                         zip(df["race_id"], df["umaban"], df["ijyo_cd"])]
            self.meta["scratches_fetched"] = True
        except Exception as error:   # 取消を取れなくても build は止めない（印を残す）
            self.meta["scratches_fetched"] = False
            self.meta["scratches_error"] = f"{type(error).__name__}: {error}"
        self.meta["fetched_at"] = datetime.now(JST).isoformat(timespec="seconds")
        src = RACE_FETCH / "versions" / ctx["race_fetch_version"]
        dst = RACE_DIR / "versions" / ctx["race_version"]
        stats = copy_live_version(src, dst, scratches)
        self.meta["umaban00_removed"] = stats["removed_umaban00"]
        self.meta["scratches_count"] = stats["applied"]
        self.meta["scratches_unmatched"] = stats["unmatched"]
        self.meta["scratches_not_found"] = stats["not_found"]

    def _verify(self) -> None:
        for name in ("rows.parquet", "features.parquet", "meta.json", "seq.npy", "seq_meta.json"):
            if not (self.dir / name).is_file():
                raise BuildError(f"{name} ができていない")
        meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        checks = meta.get("checks", [])
        self.meta["checks"] = checks
        bad = [c for c in checks if c.get("status") != "ok"]
        if not checks or bad:
            raise BuildError(f"build_table の検査が ok でない: {bad or '検査が空'}")
        import pandas as pd
        rows = pd.read_parquet(self.dir / "rows.parquet", columns=["race_id", "race_date", "has_result"])
        today = rows[(rows["race_date"].dt.date == self.day) & (~rows["has_result"])]
        self.meta["target_rows"] = int(len(today))
        self.meta["target_races"] = int(today["race_id"].nunique())


def _find(pattern: str, text: str, what: str) -> str:
    m = re.search(pattern, text)
    if not m:
        raise BuildError(f"出力から {what} を読めない")
    return m.group(1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", required=True, help="予想するレースの開催日 YYYY-MM-DD")
    ap.add_argument("--no-dedupe", action="store_true", help="調教の完全な重複を除かない")
    ap.add_argument("--no-reuse", action="store_true")
    ap.add_argument("--race-version", default=None)
    ap.add_argument("--training-version", default=None)
    ap.add_argument("--prune", action="store_true", help="新しい 3 つより古い build を消す（明示したときだけ）")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        day = date.fromisoformat(a.date)
    except ValueError:
        ap.error(f"--date は YYYY-MM-DD: {a.date}")
    if bool(a.race_version) != bool(a.training_version):
        ap.error("--race-version と --training-version は両方指定する")
    dedupe = not a.no_dedupe

    if a.dry_run:
        stamp = "<BUILD_ID>"
        build_dir = BUILDS / build_name(stamp, dedupe)
        ctx = {"build_dir": build_dir, "dedupe": dedupe, "day": day, "pinned": bool(a.race_version),
               "dataset_id": stamp,
               "training_version": a.training_version or f"{build_name(stamp, dedupe)}_merged"}
        if a.race_version:
            ctx["race_version"] = a.race_version
        reuse = None if (a.no_reuse or a.race_version) else find_reusable(BUILDS, day, dedupe)
        print(f"[dry-run] date={day} dedupe={dedupe} build_dir={rel(build_dir)}")
        print(f"[dry-run] reuse: {reuse if reuse else 'なし（新しく作る）'} "
              f"（再利用の条件: race_fetched_at > {reuse_threshold(day).isoformat()}）")
        for s in stage_commands(ctx):
            print(f"\n== {s['name']}\n  cmd: {' '.join(s['cmd'])}")
            for k, v in s.get("env", {}).items():
                print(f"  env: {k}={v}")
        print("\n[dry-run] 何も書いていません")
        return 0

    if not a.no_reuse and not a.race_version:
        hit = find_reusable(BUILDS, day, dedupe)
        if hit:
            print(f"再利用: {hit}")
            print(hit)
            return 0
    builder = Builder(day, dedupe=dedupe, race_version=a.race_version,
                      training_version=a.training_version)
    try:
        out = builder.execute()
    except Exception as error:
        print(f"失敗: {error}", file=sys.stderr)
        return 1
    print(f"完成: {out}")
    if a.prune:
        print("prune:", prune(BUILDS))
    print(out)
    return 0


def build(day: str, *, dedupe: bool = True, reuse: bool = True) -> Path:
    """Task 8 などから呼ぶ入口。完成した build のディレクトリを返す（失敗は BuildError）。"""
    d = date.fromisoformat(day)
    if reuse:
        hit = find_reusable(BUILDS, d, dedupe)
        if hit:
            return hit
    return Builder(d, dedupe=dedupe, race_version=None, training_version=None).execute()


if __name__ == "__main__":
    raise SystemExit(main())
