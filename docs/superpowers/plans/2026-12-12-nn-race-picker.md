# NN レース選択スキル Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 日付を渡すと、その日のまだ走っていないレースのうち NN の規則（`eh_n` ≥ T）に該当するレースと上位3頭を出す。依頼のたびに作って保存し、候補モデルの作成・比較・手動の切り替えもできるようにする。

**Architecture:** 前向きの検証（2026-12-09）で使った経路を、`--date` を取る1本の入口にまとめる。経路は、JV-Link の通常取得 → 調教の統合 → データセット → `build_table.py` → `build_seq.py` → 保存済みの前日用モデル `ftp_final` で予測 → `select_rule` で選択。純粋な関数は `scripts/ml/nn/live_lib.py` に集め、テストする。取り込み・予測・入口・モデル管理・候補作成は、それぞれ別のスクリプトに分ける。出力はすべて `data/ml/live/` の下に置く。

**Tech Stack:** Python 3.13（`.venv`）、pandas、PyTorch（`nnlib.py`）、pywin32（JV-Link）、pytest

**Spec:** `docs/superpowers/specs/2026-12-12-nn-race-picker-design.md`

## Global Constraints

- 書き換えない場所: 次の CURRENT と、検証に使った表は書き換えない（spec §2 反目標）。
  - `data/_40y/CURRENT`・`data/ml/datasets/CURRENT`・`data/training/CURRENT`
  - `data/ml/explore/nn/`・`data/ml/explore/nn_fwd/`
- 版の置き場: 新しい版は `data/_40y/versions/<id>` と `data/training/versions/<id>` に**足すだけ**にする。これは以前の前向きの検証と同じやり方。
- 使わないもの: 2026-12-12 10時台の生成物は使わず、消さず、上書きしない（spec §10）。
  - `data/_40y/versions/20261212T011125Zd12`
  - `data/training/versions/20261212T011134Z_merged`
  - `data/ml/explore/nn_today/`
- モデル: 既定のモデルは `data/ml/explore/nn/runs/ftp_final/seed{0,1,2}_global.pt`。
- 外す列: 前日条件で外す列の接頭辞は `scripts/ml/nn/wf_chain_preday.ps1` の `$drop` をそのまま写す。
- 閾値: 主の T は `select_rule.saved_rule("wfp")["T"]`（1.7938）、副は `select_rule.thresholds("wfp")[2.10]`。
- 実行環境: Windows で `.venv\Scripts\python.exe` を使う。予測は CPU で行う。GPU を使う学習は `nnlib.wait_until_gpu_free` に従う。
- 境界: `keiba_ml` → `keiba` の境界を崩さない（`CLAUDE.md`）。Jev は呼ばない。
- テスト: `tests/ml/` に置き、`pytest.importorskip("torch")` を付ける。`scripts/ml/nn/*.py` の読み込み方は `tests/ml/test_ml_roi_lib.py` に倣う。
- 健全性: 2025年を予測し直し、参照の予測との |差| の許容は **0**。参照は **CPU で作ったもの**にする。
  - 保存済みの `seed<k>_global_2025.parquet` は GPU で書かれているので、CPU の予測とビット単位で一致するとは限らない。
  - 参照は Task 6 で一度だけ作る。GPU の参照との最大差は記録に残す。
- 変えないもの: `fwd_predict.py` は変更も再実行もしない。走らせると `data/ml/explore/nn_fwd/runs/` を上書きする。
- CURRENT の確認: 取り込みを走らせる前後で、3つの CURRENT（`data/_40y`・`data/training`・`data/ml/datasets`）の中身を控えて比べる。`live_build.py` が毎回これを行い、変わっていたら止める。
- ディスク: build は1回あたり数 GB。`live_build.py --prune` を明示したときだけ、最新3つより古い build を消す。自動では消さない。

## Review Focus

1. **開催の無い日・データに無い日付を渡したとき。** 例外にせず「開催なし」と出して保存する。Task 6 のテスト `test_no_races_day` で固定する。
2. **該当レースが0件の日。** 「該当なし」と出す。これは正常で、終了コードは 0。Task 4 のテスト `test_render_no_picks` で固定する。
3. **結果が一部だけ出ている日に依頼したとき**（当日の午後など）。結果のあるレースは出馬表の状態に戻せないので、予測の対象を結果の無いレースだけにする。結果のあるレースの数は出力に書く。Task 4 のテスト `test_target_mask_mixed_day` で固定する。
4. **出走取消の馬が出馬表に残ったままのとき。** その馬を予測から外し、頭数を数え直す。Task 3 のテスト `test_live_scratched_dropped` で固定する。
5. **枠順が決まる前（出走馬名表 data_kubun 1。馬番 "00"）に依頼したとき。**
   - 予測せず、「出馬表が未確定（枠順の発表後に依頼してください）」と出す。終了コードは 0 で、結果は保存しない。
   - 馬番 "00" の行は、データセットを作る前に live の版から除く。同じ race_id・馬番が重なって壊れるのを防ぐため。前例は `data/_40y/versions/20261122T002221Z_nouma00`。
   - Task 4 のテスト `test_target_mask_not_final` と、Task 5 の除去で固定する。
6. **同じ日付を2回依頼したとき。** 2回目は保存を返し、`--rebuild` で作り直す。作り直しても前の結果は消さない。Task 6 のテスト `test_reuse_saved_picks`・`test_rebuild_keeps_old` で固定する。

---

### Task 1: 出馬表と出走取消が JV-Link でどう届くかを確かめる（調査。コードは残さない）

結果の扱い方が Task 3 の中身を決める。今日（12-12、土曜）は明日 12-13 の出馬表がある。

出馬表の状態で取消がどう届くかは、取消の発表後からレース結果が出る前までに取った版でしか見えない。そこで2回取る。
- 1回目: 今日（12-13 の出馬表の状態）
- 2回目: 12-13 の朝、最初のレースの前

それでも取消の馬が見つからなければ、メモに「未確認」と書く。その場合は Task 3 だけで出荷し、出力に「取消の反映は未確認」と書く（Task 4 の `render` が `scratch_verified: false` を見て出す）。

**Files:**
- Create: `docs/ml/live_probe_20261212.md`（調べた結果のメモ）

- [ ] **Step 1: 通常取得で直近のレースを別の場所に取る**

Run: `.venv\Scripts\python.exe scripts/update_data.py --kind race --fromdate 20261205000000 --option 1 --data-dir data/ml/live/probe`
Expected: `data/ml/live/probe/versions/<id>/` ができる。`data/_40y` は変わらない。

- [ ] **Step 2: 12-13 の行の data_kubun と取消の表し方を数える**

`race_horses.csv` の 20261213 のレースについて、次を出す。
- `data_kubun` の内訳
- `result_ijyo_cd` の内訳
- 取消の馬（JRA の発表と突き合わせる。今日の結果が届いていれば 12-12 の取消も見る）の行の中身

`races.csv` の `data_kubun` と `syusso_tosu` も見る。

- [ ] **Step 3: 判断をメモに書く**

次の 3 つのどれに当たるかをメモに書く。
- (a) 出馬表の SE に `result_ijyo_cd` 1/2/3 が入る → Task 3 だけで足りる
- (b) 取消の馬の行が消える → 何もしなくてよい
- (c) 蓄積系に取消が出ない → Task 3b（速報系 0B16 の取り込み）を足す

あわせて、`data_kubun` 1/2 の行に結果の列が空で届くことを確かめる。中身が空ならよい（Task 8 の「結果を消す」検査で、空にする列の一覧に使う）。

- [ ] **Step 4: Commit**（`docs/ml/live_probe_20261212.md` だけ）

### Task 2: 調教の完全に同じ行を除く（切り替え可能）

**Files:**
- Modify: `src/keiba_ml/features/training.py`（`normalize_workouts` と `load_workouts`）
- Test: `tests/ml/test_ml_training_features.py`

**Interfaces:**
- Produces:
  - `normalize_workouts(slope, wood, *, dedupe: bool = True) -> pd.DataFrame`
  - `load_workouts(version="", *, data_dir=..., cache_dir=None, dedupe: bool | None = None)`
    - `dedupe=None` のときは環境変数 `KEIBA_TRAINING_DEDUPE` を読む。`"1"` のときだけ除き、未設定または `"0"` なら除かない
      （2026-12-12 の最終レビューで改訂。当初の「既定は除く」は CatBoost の経路を変えるので誤り）。
    - キャッシュの名前: 除くときは `workouts_v4_<version>.parquet`（判定を生の全列に直した版。使う列だけで判定していた `v3` は読まない）、除かないときは今の `workouts_v2_<version>.parquet`。既存のキャッシュはそのまま、除かない方として使える。
- 呼び出し元: `combined` の特徴量（`features/training.py` 内の `load_workouts` の呼び出し）は変えない。環境変数で切り替える。

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_normalize_workouts_drops_exact_duplicates():
    slope = _slope_rows(n=4)                    # 既存のテストの作り方に合わせる
    dup = pd.concat([slope, slope.iloc[[0]]], ignore_index=True)
    a = T.normalize_workouts(slope, _empty_wood())
    b = T.normalize_workouts(dup, _empty_wood())
    pd.testing.assert_frame_equal(a, b)          # 重複行は z の計算前に除かれる

def test_normalize_workouts_keeps_duplicates_when_disabled():
    dup = pd.concat([_slope_rows(n=4), _slope_rows(n=4).iloc[[0]]], ignore_index=True)
    assert len(T.normalize_workouts(dup, _empty_wood(), dedupe=False)) == 5

def test_load_workouts_cache_name_depends_on_dedupe(tmp_path, monkeypatch):
    # 除くときは workouts_v3_<v>、除かないときは workouts_v2_<v> を書く
    ...
```

- [ ] **Step 2: 失敗することを確かめる**

Run: `.venv\Scripts\python.exe -m pytest tests/ml/test_ml_training_features.py -k "duplicates or cache_name" -v`
Expected: FAIL

- [ ] **Step 3: 実装する**

重複は、生の行（`data_kubun != "0"` で絞った後）の全列が一致するものを `drop_duplicates()` で除く。除くのは `_day_z` を計算する前。

- [ ] **Step 4: テスト全体を通す**

Run: `.venv\Scripts\python.exe -m pytest tests/ml -q`
Expected: PASS

- [ ] **Step 5: Commit**

### Task 3: 出馬表の取消の馬をデータセットの段階で外す

`races.py` は今、取消の馬を外しているのが**結果のある行だけ**。出馬表の取消の馬は特徴量（レース内の相対値・出走馬の平均・`field_size`）に入ったままになっている。

**Files:**
- Modify: `src/keiba_ml/dataset/races.py`（`df = df[~(df["has_result"] & ijyo.isin(...))]` の行）
- Test: `tests/ml/test_ml_dataset.py`

**Interfaces:**
- Produces: データセットから、出馬表の行でも `result_ijyo_cd` が 1/2/3 の馬が消える。`field_size` は残った馬で数える（今の `groupby.transform("size")` がその後に来るので、そのまま数え直しになる）。
- `scripts/ml/predict.py` の `live_rows` は、この変更の後は何もしない処理になる。変えない。

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_live_scratched_dropped():
    # 出馬表（data_kubun "2"）の3頭のうち1頭が result_ijyo_cd "1"
    df = _build_from_raw(races=[_race("R1", kubun="2")],
                         runners=[_runner("R1", "01", kubun="2"), _runner("R1", "02", kubun="2", ijyo="1"),
                                  _runner("R1", "03", kubun="2")])
    assert list(df["umaban"]) == ["01", "03"]
    assert set(df["field_size"]) == {2}
```

- [ ] **Step 2: 失敗することを確かめる**

Run: `.venv\Scripts\python.exe -m pytest tests/ml/test_ml_dataset.py::test_live_scratched_dropped -v`
Expected: FAIL（3頭残る）

- [ ] **Step 3: 実装する**

条件から `df["has_result"] &` を外す。直上のコメントも「出馬表の行も同じ」に直す。

- [ ] **Step 4: 通す**

Run: `.venv\Scripts\python.exe -m pytest tests/ml -q`
Expected: PASS

- [ ] **Step 5: Commit**

### Task 3b（Task 1 が (c) のときだけ）: 速報系の出走取消を読む

**Files:**
- Create: `src/keiba/ingest/scratches.py`（`JVRTOpen("0B16", "YYYYMMDD")` で AV レコードを読み、`(race_id, umaban, ijyo_cd)` を返す）
- Test: `tests/test_scratches.py`（固定長レコードの分解を、仕様書の位置で作ったバイト列で試す）

**Interfaces:**
- Produces: `fetch_scratches(day: str) -> pd.DataFrame`（列 `race_id, umaban, ijyo_cd`）と `parse_av(raw: bytes) -> dict`
- Task 5 の取り込みが、この結果を live のレースの版の `race_horses.csv` の `result_ijyo_cd` に書き込んでから、データセットを作る。

JVRTOpen の呼び方は `scripts/fetch_odds_ts.py` に倣う。レコードの位置は `vendor/jravan-sdk-500-64bit/ドキュメント/JV-Data仕様書_4.9.0.1.pdf` の AV で確かめる。テストは TDD の5ステップで行う。

### Task 4: live_lib — 予測の対象・検査・選択・表示の純粋な関数

**Files:**
- Create: `scripts/ml/nn/live_lib.py`
- Test: `tests/ml/test_ml_live_lib.py`

**Interfaces:**
- Consumes: `select_rule.eh_from_scores(ps, rows)`（`picks`・`eh_n`・`fs` を返す）
- Produces（後のタスクが使う）:
  - `PREDAY_DROP: list[str]`
    - `wf_chain_preday.ps1` の `$drop` を写したもの。テストで ps1 の文字列と一致することを確かめる。
  - `target_mask(rows: pd.DataFrame, day: str, races_on_day: int) -> tuple[np.ndarray, dict]`
    - `day` は `"YYYY-MM-DD"`。
    - 返す mask: `race_date == day` かつ、レース内のどの行も `has_result` が False のレースの行。
    - 返す dict: `{"races_total", "races_target", "races_with_result", "races_not_final"}`
    - `races_on_day` は、live の版の `races.csv` にあるその日の平地のレース数。データセットに行の無いレース（馬番 "00" だけだったレース）を `races_not_final` に数える。
  - `all_done_mask(rows, day) -> np.ndarray`
    - 対象日の全レースに結果がある日の mask（過去の日付用。的中も出す）。
  - `suspicious_missing(feats: pd.DataFrame, target: np.ndarray, ref: np.ndarray, cols: list[str]) -> list[str]`
    - 対象の行で全部欠損で、かつ ref の行で欠損の割合が 99% 未満の列を返す。
  - `pick_races(ps: list[pd.Series], rows: pd.DataFrame, t_main: float, t_sub: float) -> pd.DataFrame`
    - `eh_from_scores` を呼び、全レースの `eh_n` に `tier` 列を付ける（"★★"：≥ t_sub、"★"：≥ t_main、""）。
    - 上位3頭の `qn` も付ける。
  - `match_rate_threshold(eh_ref: pd.Series, t_ref: float, eh_cand: pd.Series) -> float`
    - ref で `≥ t_ref` が k 件のとき、cand の降順 k 番目の値を返す。同値の扱いは `select_rule.choose_t` と同じく、組をまとめて含める。
  - `render(result: dict) -> str`
    - Markdown を返す。「該当なし」「開催なし」「出馬表が未確定」と、取消を反映した時刻の注記を含める。
    - `scratch_verified` が false なら「取消の反映は未確認」の注記を出す。

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_preday_drop_matches_ps1():
    ps1 = (ROOT / "scripts/ml/nn/wf_chain_preday.ps1").read_text(encoding="utf-8")
    assert all(p in ps1 for p in LL.PREDAY_DROP) and len(LL.PREDAY_DROP) > 0

def test_target_mask_mixed_day():
    rows = _rows([("R1", "2026-12-13", True), ("R2", "2026-12-13", False), ("R3", "2026-12-14", False)])
    m, info = LL.target_mask(rows, "2026-12-13", races_on_day=2)
    assert set(rows.loc[m, "race_id"]) == {"R2"}
    assert info == {"races_total": 2, "races_target": 1, "races_with_result": 1, "races_not_final": 0}

def test_target_mask_not_final():
    rows = _rows([("R2", "2026-12-13", False)])
    m, info = LL.target_mask(rows, "2026-12-13", races_on_day=3)
    assert info["races_not_final"] == 2

def test_render_not_final():
    assert "出馬表が未確定" in LL.render({"status": "not_final", ...})

def test_suspicious_missing():
    feats = pd.DataFrame({"a": [np.nan, np.nan, 1.0, 2.0], "b": [np.nan, np.nan, np.nan, np.nan]})
    tgt = np.array([True, True, False, False]); ref = ~tgt
    assert LL.suspicious_missing(feats, tgt, ref, ["a", "b"]) == ["a"]

def test_match_rate_threshold():
    ref = pd.Series([2.0, 1.9, 1.5, 1.0]); cand = pd.Series([3.0, 2.5, 2.4, 0.1])
    assert LL.match_rate_threshold(ref, 1.8, cand) == 2.5    # ref で2件 → cand の2番目

def test_pick_races_tiers():
    # eh_n が t_sub 以上・t_main 以上・未満の3レースで tier が "★★", "★", ""
    ...

def test_render_no_picks():
    assert "該当なし" in LL.render({"status": "ok", "picks": [], ...})

def test_render_no_races():
    assert "開催なし" in LL.render({"status": "no_races", ...})
```

- [ ] **Step 2: 失敗することを確かめる**

Run: `.venv\Scripts\python.exe -m pytest tests/ml/test_ml_live_lib.py -v`
Expected: FAIL（モジュールが無い）

- [ ] **Step 3: 実装する**

`scripts/ml/nn/live_lib.py` に上の関数を書く。`pick_races` は `eh_from_scores` を経由し、上位3頭の並びを作り直さない。

- [ ] **Step 4: 通す**

Run: `.venv\Scripts\python.exe -m pytest tests/ml/test_ml_live_lib.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

### Task 5: live_build — 取り込みから特徴量表・系列まで

**Files:**
- Create: `scripts/ml/nn/live_build.py`
- Modify: `scripts/ml/nn/build_table.py`
  - `keep` に `"bamei"` を足す（列があるときだけ）。
  - 環境変数 `KEIBA_NN_OUT` などは今のまま。

**Interfaces:**
- Consumes:
  - `update_data.py`・`dump_raw.py`・`fwd_merge_training.py`・`build_dataset.py`・`build_table.py`・`build_seq.py`（すべてサブプロセスで呼ぶ）
  - Task 2 の `KEIBA_TRAINING_DEDUPE`、Task 3b の `fetch_scratches`（あれば）
- Produces:
  - `build(day: str, *, dedupe: bool = True, reuse: bool = True) -> Path`
    - 返すのは `data/ml/live/builds/<build_id>/`（build_id = 取り込み時刻 UTC `YYYYMMDDTHHMMSSZ`。除かない場合は末尾に `_nodedupe`）。
  - その中の `build.json` に次を書く。
    - `race_version`・`training_version`・`dataset_id`・`table_dir`（= build のディレクトリ）
    - `fetched_at`（取消をいつ時点まで反映したか）・`dedupe`・`status`（"complete" で完成）
  - CLI: `python scripts/ml/nn/live_build.py --date 2026-12-13 [--no-dedupe] [--no-reuse] [--race-version ID --training-version ID] [--prune]`
    - `--race-version` / `--training-version`: 取り込みを飛ばし、既存の版（`data/_40y/versions`・`data/training/versions`）でデータセット以降を作る。Task 8 で使う。

手順（コマンドの細かな形は実装担当が決める。下の値は固定）:

1. レース: `update_data.py --kind race --fromdate 20261017000000 --option 1 --data-dir data/ml/live/race_fetch` で取得する（`--data-dir` を守ることはコードで確認済み）。
   - できた版を `data/_40y/versions/<id>_live` に複製する。CURRENT は触らない。
   - 複製するとき、`race_horses.csv` の馬番 "00" の行を除き、除いた数を `build.json` に書く。
2. 調教: `dump_raw.py --dataspec SLOP --fromdate 20261101000000 --option 1` で生レコードを取り、WOOD も同じに取る。`update_data.py --kind training --from-raw <SLOP> --from-raw <WOOD> --data-dir data/ml/live/training_fetch` で版にする。`fwd_merge_training.py data/training/versions/20261108T122115Z <recent> <build_id>_merged --cutoff 2026-11-01` で統合する。
3. データセット: `build_dataset.py --race-data-dir data/_40y --race-version 20261018T155011Z --race-version <id> --ml-data-dir data/ml/live/datasets`
4. 表と系列: 環境変数を設定し、`build_table.py` と `build_seq.py --no-var --name seq` を走らせる。
   - `KEIBA_NN_OUT=<build dir>`
   - `KEIBA_ML_DIR=data/ml/live/datasets`
   - `KEIBA_SEQ_DS=data/ml/live/datasets/<dataset_id>/runners.parquet`
   - `KEIBA_TRAINING_VERSION=<build_id>_merged`
   - `KEIBA_TRAINING_DEDUPE=1|0`
5. 再利用: `reuse` が真で、同じ日付の完成した build があり、その `fetched_at` が対象日の前日 18:00 より後なら（2026-12-13 のレビュー対応で、判定は出馬表を取り始めた時刻 `race_fetched_at` に変えた。`fetched_at` は取消を取った時刻）、新しく作らずそれを返す。前日の夜以降に取った出馬表ならそれ以上は変わらないとみなす。当日朝の取消を反映したいときは `--no-reuse` で作り直す。
6. 途中で失敗したら `status` を "failed" にして止める。作りかけを完成扱いにしない。

- [ ] **Step 1: `--date` を受けて各段のコマンドを表示するだけの `--dry-run` を書き、目で確かめる**

Run: `.venv\Scripts\python.exe scripts/ml/nn/live_build.py --date 2026-12-13 --dry-run`
Expected: 上の 1〜4 のコマンドと環境変数が表示され、何も書かれない。

- [ ] **Step 2: 本当に走らせる（約30分。バックグラウンドで実行）**

Run: `.venv\Scripts\python.exe scripts/ml/nn/live_build.py --date 2026-12-13`
Expected: `build.json` の `status` が "complete" になる。`build_table.out` 相当のログに `checks` がすべて ok と出る。`data/_40y/CURRENT`・`data/training/CURRENT`・`data/ml/datasets/CURRENT` が実行前と同じ内容（`git diff` は効かないので、実行前後で中身を表示して比べる）。

- [ ] **Step 3: Commit**（`live_build.py` と `build_table.py`）

### Task 6: live_predict と入口 nn_picks — 予測・検査・保存・表示

**Files:**
- Create: `scripts/ml/nn/live_predict.py`
  - `predict_day(build_dir: Path, day: str, model: dict) -> dict`
- Create: `scripts/ml/nn/nn_picks.py`（入口の CLI）
- Test: `tests/ml/test_ml_live_lib.py`（保存と再利用の部分）

**Interfaces:**
- Consumes: Task 4 の関数、Task 5 の `build()`、Task 7 の `active_model() -> dict`
- `predict_day` の流れ:
  1. `L.TABLE = build_dir` として表を読む。`meta["num"]`・`meta["cat"]` から `PREDAY_DROP` を除く。`Prep` を学習期間 2014〜2023 で fit する（`fwd_predict.py` と同じ）。
  2. 健全性 2025: 種ごとに CPU で予測し、`model["ref_2025"][seed]` の parquet と比べる。行の組が同じで |差| = 0 であることを確かめる。
     - `fwd_predict.py` の当該部分を写して、`live_predict.py` の関数 `sanity_2025(...)` にする。`fwd_predict.py` は変えない。
     - 参照の作成: `live_predict.py --make-ref ftp_final` で行う。元の表 `data/ml/explore/nn` は読むだけで、2025年を CPU で予測して `data/ml/live/models/ftp_final/ref2025_seed{k}.parquet` に書く。GPU の保存済みとの最大差は `model.json` の `gpu_ref_maxdiff` に残す。
  3. `suspicious_missing` で列を検査する。ref は、結果のある行のうち対象日より前の28日。1列でもあれば止める。
  4. 対象の行を予測し、`pick_races` で選ぶ。各レースで、予測した頭数と `rows["field_size"]` が一致しなければ止める（spec §7 の毎回 3）。
     レース名は `build.json` の `race_version` の `races.csv` の `race_name` から引く。
  5. 取消を反映した馬の数（データセットにある出馬表の頭数）と、`build.json` の `fetched_at` を結果に入れる。
- 保存:
  - `data/ml/live/picks/<YYYYMMDD>/<created_utc>.json` と、同じ名前の `.md`
  - `data/ml/live/picks/<YYYYMMDD>/latest`（ファイル名を書いたテキスト）
- `nn_picks.py --date YYYY-MM-DD [--rebuild] [--no-dedupe]`:
  - `latest` があり `--rebuild` が無ければ、その `.md` を表示して終わる（数秒）。
  - 無ければ `build()` → `predict_day()` → 保存 → 表示。
  - 終了コード: 正常（該当なし・開催なしを含む）は 0、検査の失敗は 2。
- 結果の dict の鍵（`render` が使う）:
  - `status`（"ok" / "no_races"）、`date`、`created_at`、`fetched_at`、`model_id`
  - `t_main`・`t_sub`、`versions`（レース・調教・データセット・表）、`sanity`
  - `races_total`・`races_target`・`races_with_result`
  - `picks`: `[{race_id, jyo, race_num, race_name, kyori_m, track_kind, field_size, eh_n, tier, horses: [{umaban, bamei, qn}]}]`
  - 結果が出揃った過去の日付なら `hits` も入れる。

- [ ] **Step 1: 失敗するテストを書く**（保存・再利用・開催なしの部分。予測そのものは Task 8 の受け入れで確かめる）

```python
def test_no_races_day(tmp_path):
    res = LP.result_for_empty_day("2026-12-15", model={"id": "ftp_final"}, fetched_at="...")
    assert res["status"] == "no_races" and "開催なし" in LL.render(res)

def test_reuse_saved_picks(tmp_path):
    P.save(tmp_path, _result("2026-12-13", created="20261212T120000Z"))
    assert P.load_latest(tmp_path, "2026-12-13")["created_at"] == "20261212T120000Z"

def test_rebuild_keeps_old(tmp_path):
    P.save(tmp_path, _result("2026-12-13", created="20261212T120000Z"))
    P.save(tmp_path, _result("2026-12-13", created="20261213T000000Z"))
    assert len(list((tmp_path / "20261213").glob("*.json"))) == 2
    assert P.load_latest(tmp_path, "2026-12-13")["created_at"] == "20261213T000000Z"
```

（`save` / `load_latest` は `live_lib.py` に置く: `save(root: Path, result: dict) -> Path`、`load_latest(root: Path, day: str) -> dict | None`）

- [ ] **Step 2: 失敗することを確かめる** → **Step 3: 実装する** → **Step 4: 通す**

Run: `.venv\Scripts\python.exe -m pytest tests/ml/test_ml_live_lib.py -v`
Expected: PASS

- [ ] **Step 5: CPU の参照を作る**

Run: `.venv\Scripts\python.exe scripts/ml/nn/live_predict.py --make-ref ftp_final`
Expected: `ref2025_seed{0,1,2}.parquet` ができる。`model.json` に `gpu_ref_maxdiff` が記録される（値は報告するだけで、合否には使わない）。
同じコマンドの2回目は、CPU どうしで |差| 0 を表示して終わる（決定的であることの確認）。

- [ ] **Step 6: Commit**

### Task 7: モデルの採用・戻し（active.json / history.jsonl）

**Files:**
- Create: `scripts/ml/nn/nn_model.py`
- Test: `tests/ml/test_ml_live_lib.py`（記録の読み書き）

**Interfaces:**
- モデルの記録 `model.json` の鍵:
  - `id`、`seeds`、`weights: {seed: path}`、`ref_2025: {seed: path}`、`drops`
  - `t_main`、`t_sub`、`created_at`、`base`（元のモデルの id）、`fit_range`、`note`
- 既定のモデル `ftp_final`: `data/ml/live/models/ftp_final/model.json` を初回に作る。
  - 重みは既存のファイルへのパスで持ち、複製しない。
  - `t_main`・`t_sub` は、作るときに `select_rule.saved_rule("wfp")["T"]` と `select_rule.thresholds("wfp")[2.10]` を一度だけ計算し、**固定値として書く**。
  - テストでは `data/` を読まずに済むよう、雛形を引数で渡せるようにする: `active_model(root, default: dict | None = None)`。
- 関数（`live_lib.py` に置く）:
  - `active_model(root=Path("data/ml/live")) -> dict`（`active.json` が無ければ `ftp_final` を書いて返す）
  - `adopt(root, model_id: str, reason: str) -> None`（`history.jsonl` に1行足して `active.json` を書き換える）
  - `rollback(root) -> str`（1つ前に戻す。戻した id を返す。履歴が無ければ ValueError）
- CLI: `nn_model.py show | list | adopt <id> --reason "..." | rollback`。`adopt` は `--reason` 必須。

- [ ] **Step 1: 失敗するテストを書く**

```python
DEFAULT = {"id": "ftp_final", "t_main": 1.7937591075897217, "t_sub": 1.95, ...}

def test_active_defaults_to_ftp_final(tmp_path):
    m = LL.active_model(tmp_path, default=DEFAULT)
    assert m["id"] == "ftp_final" and m["t_main"] == pytest.approx(1.7937591075897217)

def test_adopt_and_rollback(tmp_path):
    LL.active_model(tmp_path, default=DEFAULT); _write_model(tmp_path, "cand1")
    LL.adopt(tmp_path, "cand1", reason="test")
    assert LL.active_model(tmp_path)["id"] == "cand1"
    assert LL.rollback(tmp_path) == "ftp_final"
    assert len((tmp_path / "history.jsonl").read_text(encoding="utf-8").splitlines()) == 2
```

- [ ] **Step 2〜4: 失敗を確かめる → 実装 → 通す**（`pytest tests/ml/test_ml_live_lib.py -v`）
- [ ] **Step 5: Commit**

### Task 8: 受け入れ検査（spec §7 の 1〜4）

**Files:**
- Create: `scripts/ml/nn/live_accept.py`（検査 2・3 を自動で行う）
- Create: `docs/ml/live_accept_20261212.md`（結果）

- [ ] **Step 1: 検査 1・2 — 重複除去を切った build で 2026-12-06 を予測し、`nn_fwd` の前日条件の結果と比べる**

`live_build.py --date 2026-12-06 --no-dedupe --race-version 20261209T031513Z --training-version 20261209T031542Z_merged` で build を作る。前向きの検証と同じ版に固定し、取り直しによる差とコードによる差を分けるため。
`predict_day` で予測する。比べる相手は、`data/ml/explore/nn_fwd/runs/fwd_ftp_final/seed{0,1,2}_global_fwd.parquet`（実在を確認済み。読むだけ）を同じ `pick_races` に通したもの。

Expected:
- 健全性は |差| 0。
- 2026-12-06 の全レースで、`eh_n` の差の最大を記録する（参照の `nn_fwd` は GPU 由来なので合否には使わない。
  実行結果は最大 9.8e-6 で、当初の目安 1e-6 は未達。spec §7 の受け入れ2）。
- 選ばれるレースと上位3頭が完全に一致する。

注意: 2026-12-06 は結果のある日なので、`target_mask` の代わりに `all_done_mask` で全レースを比べる。

- [ ] **Step 2: 検査 1（重複除去あり）— 同じ日を除去ありの build で予測する**

Expected: 健全性は |差| 0（学習期間に重複は無い）。選ばれるレースと上位3頭の違いは、合否に使わず記録として書く。

- [ ] **Step 3: 検査 3 — 2026-12-06 の結果を消して出馬表の状態にし、作り直す**

`live_accept.py blank` で次を行う。
- live のレースの版を `data/_40y/versions/<id>_blank1206` に複製する。
- 20261206 のレースの `races.csv` と `race_horses.csv` の `data_kubun` を "2" にする。
- Task 1 で確かめた「出馬表では空の列」を空にする。ただし `result_ijyo_cd` の 1/2/3（取消・除外）は残す。消すと取消の馬が戻って頭数が変わり、必ず不一致になる。
- 版は Step 1 と同じ `20261209T031513Z` を元にし、重複除去も同じく切る。

そのうえで、データセット → 表 → 系列 → 予測を作り直す。

Expected: 2026-12-06 の全頭の点数が、結果のある build と |差| ≤ 1e-6。選ばれるレース・上位3頭も一致する。一致しなければ、どの列が違うかを `feats` の比較で出して止める。

- [ ] **Step 4: 検査 4 — 実行時点の次の開催日を端から端まで**

Run: `.venv\Scripts\python.exe scripts/ml/nn/nn_picks.py --date <実行時点の次の開催日>`
Expected: 終了コード 0。表示に以下が出る。
- 対象のレース数と該当数
- ★の段階
- 上位3頭の馬番・馬名
- 取消をいつ時点まで反映したか

2回目の実行は数秒で同じ表示を返す。

- [ ] **Step 5: 結果を `docs/ml/live_accept_20261212.md` に書いて Commit**

### Task 9: 候補モデルの作成と比較（spec §6）

**Files:**
- Create: `scripts/ml/nn/nn_candidate.py`
- Test: `tests/ml/test_ml_live_lib.py`（期間の切り方）

**Interfaces:**
- Consumes:
  - `run_ft.finetune(model, rb, "pl+bce", seed, device, log)`（`FT` の lr 1e-4・4エポック・bs 64 をそのまま使う。固定エポックなので ES は使わない）
  - `live_lib.match_rate_threshold`・`pick_races`・`adopt`
- Produces:
  - `candidate_periods(last_result_day: str, holdout_weeks: int = 12) -> dict`
    - 返す期間は `{"train": ("2025-01-01", d), "compare": (d+1, last_result_day)}`。d は `last_result_day − holdout_weeks 週`。
  - CLI: `nn_candidate.py --build <build_dir> [--holdout-weeks 12] [--smoke]`
- 出力: `data/ml/live/models/<cand_id>/`。cand_id は `ft_<YYYYMMDD>`（YYYYMMDD は d）。中身は次のとおり。
  - `seed{k}.pt`
  - `ref2025_seed{k}.parquet`（候補自身の健全性の参照。学習の後に CPU で予測して作る）
  - `model.json`（`t_main`・`t_sub` は `match_rate_threshold` で比較期間から決めた値）
  - `report.md`

**report.md に載せる比較:**
- 比較期間の全レースの的中（採用中のモデルと候補）
- 各モデルが選んだレースの数と的中数。区間は `select_rule.boot_day` を使い、開催日単位の 95% にする。
- 同数の頭数順との差
- 注記:「区間が広く差は確認できないことが多い／採用は `nn_model.py adopt` で手動」

**禁止:** 比較期間の結果を、学習にも閾値にも使わない。テストで固定する。

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_candidate_periods_disjoint():
    p = LL.candidate_periods("2026-12-06", holdout_weeks=12)
    assert p["train"] == ("2025-01-01", "2026-09-13") and p["compare"] == ("2026-09-14", "2026-12-06")
```

- [ ] **Step 2〜4: 失敗を確かめる → 実装 → 通す**
- [ ] **Step 5: smoke で一通り走らせる**（spec §7 の 5）

Run: `.venv\Scripts\python.exe scripts/ml/nn/nn_candidate.py --build <Task 8 の build> --smoke`

`--smoke` は種1本・1エポックで動く。

Expected:
- `report.md` と `model.json` ができる。
- `nn_model.py adopt <id> --reason smoke --force` → `show` で候補になる（smoke の候補は `--force` が要る。Task 7 の `adopt` に `force: bool = False`）。
- `rollback` で `ftp_final` に戻る。
- smoke の候補は `model.json` の `note` に "smoke" と書き、`adopt` は `--force` が無ければ拒む。

- [ ] **Step 6: Commit**

### Task 10: スキル

**Files:**
- Create: `.claude/skills/nn-race-picks/SKILL.md`

中身（spec §8）:

- description: 「日付を指定して、NN で平均2頭が見込めるレース（eh_n ≥ T）と上位3頭を出す。候補モデルの作成・採用・戻しも」
- 手順 1: 日付を `YYYY-MM-DD` にそろえる。曜日の言い方（「明日」「日曜」）は今日の日付から解く。
- 手順 2: `.venv\Scripts\python.exe scripts/ml/nn/nn_picks.py --date <日付>` を実行する。保存が無いときは約30分かかるので、バックグラウンドで実行して待つ。結果の `.md` をそのまま見せる。
- 手順 3:「作り直して」「当日の取消を反映して」と言われたら `--rebuild` を付ける。
- 候補モデル: `nn_candidate.py` で作る。`report.md` を見せ、`adopt` は所有者が明示したときだけ実行する。
- 注意として添えること:
  - 該当レースの平均は約2頭だが、年ごとに 1.9〜2.1 で揺れる。
  - G1 はほぼ選ばれない。
  - 当日朝の取消を反映した結果がいちばん検証の条件に近い。
  - 買い目・回収率は扱わない。

- [ ] **Step 1: 書く**
- [ ] **Step 2: スキルから 2026-12-13 を依頼し、保存済みの結果が数秒で出ることを確かめる**
- [ ] **Step 3: Commit**
