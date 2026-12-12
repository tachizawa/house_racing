# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## プロジェクトの現状

2026-09-22 時点。**データ取得から予想・学習・検証まで端から端まで動く。** 実データで
100レースのバックテストを実行済み（テスト 1074 件）。

設計は `docs/superpowers/specs/2026-09-22-jev-prediction-core-design.md`（**拘束力のある仕様**）。

| パス | 役割 |
|---|---|
| `src/jev_client.py` | Jev への薄いアクセス層。キー解決・例外の日本語化・並列実行のみ。**予想ロジックと重みは置かない** |
| `src/keiba/ingest/` | JV-Link からの取得、レコード分解、版付き CSV 保存（レース・血統・払戻オッズの3系統）、生レコードの保存（`rawdump`） |
| `src/keiba/data/` | 版の読み出しと `Repository`。**全公開メソッドが `as_of` を必須キーワード引数に取る** |
| `src/keiba/input/` | 利用者入力の解析・検証・馬名照合 |
| `src/keiba/features/` | 数値化。`EntryRow` しか受け取らない（結果は型で入らない） |
| `src/keiba/predict/` | 第1層・第2層・統合・予想の組み立て |
| `src/keiba/learn/` | 条件付きロジットの最尤推定と isotonic 較正 |
| `src/keiba/evaluate/` | 指標・時系列分割・バックテスト |
| `src/keiba/store/` | 予想記録の保存と利用者向けビュー（**列挙方式**で生データを漏らさない） |
| `src/keiba/features/{course,history,dossier,dossier_markdown}.py` | 3着内系統の予想用資料。API を呼ばない |
| `src/keiba/predict/{top3,top3_questions,top3_baselines}.py` | 案A・案B と Python 基準 |
| `src/keiba/evaluate/{top3_metrics,top3_backtest,coverage}.py` | 3着内の採点・比較・データ充足度 |
| `src/keiba/store/top3_records.py` | 3着内予想の記録（`data/top3/`） |
| `scripts/` | `update_data` / `predict` / `fit_weights` / `backtest` / `smoke_test` / `dossier` / `backtest_top3` / `data_coverage` |
| `src/keiba_ml/` | **機械学習系（血統・距離適性・コース適性の CatBoost ほか）。既存モデルとは独立**。モデルは `registry.py` で束ねる。説明は `docs/ml/README.md` |
| `scripts/ml/` / `configs/ml/` / `tests/ml/` | 機械学習系の CLI・設定・テスト |
| `scripts/ml/nn/` | ニューラルネット（過去走の系列）の実験コード。出力は `data/ml/explore/nn/`。結果は `docs/ml/nn_results_20261120.md` |
| `vendor/jravan-sdk-500-64bit/` | JRA-VAN SDK 5.0.0（64bit）の展開物。再配布不可のため `.gitignore` 済み |
| `data/` | 取得したデータ版・予想記録・重み。再配布不可のため `.gitignore` 済み |
| `.env` | `TYPESAFE_API_KEY`。コミットしない（`.env.example` が雛形） |

- git リポジトリは **`init` 済み・コミット0件**（branch は `master`）。
  最初のコミットを打つかは未決（方針決定なので所有者の判断を仰ぐ）。
  `.gitignore` の先頭スラッシュ漏れは 2026-09-23 に修正済み（`/data/` `/vendor/` `/tmp/`）。
  **元に戻さないこと** —— 先頭スラッシュが無いと任意の深さの `data/` に一致し、
  `src/keiba/data/` のソース3本が黙って除外される。
- ディレクトリ名は `house_racing` だが、対象は **horse racing（競馬）**。

### 版の現況（2026-09-23）

`PROMPT_VERSION` / `FEATURE_VERSION` / `RECORD_SCHEMA_VERSION` はいずれも **"3"**。
**出荷重み `20260922T135009Z`（どちらも "2"）は `check_compatible()` に弾かれる。**
次の課金実行で作る記録から学習し直す前提。経緯は
`tmp/keiba-report/report2-prompts-and-fix-plan.md` §9。

### 実データで測った性能（2026-09-22、100レース）

| 指標 | baseline（第1層のみ） | model（27特徴＋学習した重み＋較正） | 一様分布 |
|---|---|---|---|
| 上位3頭（held-out 11レース） | 45.5% | 45.5% | 23.9% |
| brier（held-out） | 1.0070 | **0.8891** | 0.9204 |
| log_loss（held-out） | 12.9761 | **2.2612** | 2.5591 |

**較正は効いており held-out でも成立する。順位の改善は示せていない。**
上位n頭の的中率は境界の同着に支配される（100レース中69件）ので、数千レース規模になるまでは
`brier` / `log_loss` で判断すること。詳細は `.superpowers/sdd/.../progress.md`。

順位については正確二項検定（ポアソン二項分布）で片側 p 値を出してある。baseline は重みを
使わないので100レース全部が held-out と等価で、30.0% 対 偶然 23.4%、**p = 0.077**——
信号はありそうだが確定しない。model の 39.0%（p = 0.0003）は89レースが学習に使われている
ので**有意として扱ってはいけない**。model と baseline の差（5pp）を見るには約770レース要る。

### プロンプトが効いているかは、学習を通さない検定の方が明確に出る

**この規模では重みの学習を挟まない方が結論が出る。** 学習に89レースを食われると
held-out が11レースしか残らないが、Jev の生の答えを直接検定すれば100レース全部使える。
レース内の並べ替え検定（勝ち馬を無作為に置き換えた分布と比べる）で:

| 対象 | 片側 p | 判定 |
|---|---:|---|
| 第1層（勝ち馬に乗った確率の合計） | **0.0088** | H0 を棄却。**効いている** |
| ↳ 過去成績を持つ馬がいる61レースだけ | **0.0006** | **材料があれば偶然の約2.6倍** |
| ↳ 過去成績が1頭も無い39レースだけ | 0.9975 | **信号ゼロ**。馬名から順位を作ってはいない |
| 第2層 `relative_ability` | **0.0003** | 交絡を除いても棄却。**効いている** |
| 第2層 `current_form` | 0.0336 | Bonferroni（α=0.01）では残らない |
| 第2層 `distance_fit` / `course_going_fit` / `transport_concern` | — | **標本 6 / 2 / 0 件で検定不能** |

第2層は必ず**2段階**で検定すること。素朴に全頭でやると4軸すべてが p<0.001 になるが、
これは交絡（Jev が答えを返すのは過去成績がある馬＝勝ちやすい馬）を拾っているだけ。
**答えが返った馬だけに限った比較**が本題。実装は
`tmp/keiba-report/verify_nullhypothesis.py` と `verify_confound.py`。

### 第2層の答えの 90.8% は「判断材料不足」だった（最優先の課題）

第2層の質問 32,645 問のうち **29,649 問（90.8%）が `insufficient`** で返った。
**記録されたトークンの 66%（$1.31）が「分からない」という答えの代金**になっている。
輸送負担の軸は 6,529 回聞いて実質的な答えは 2 回。

**原因は「データ版の取得期間が短いこと」で、馬マスタ未取得ではない。**
データ版は `fromdate=20260801000000` の7週間ぶん（564レース）しかないので、
予想対象レースより前の出走記録がほとんど存在しない。延べ1,358頭のうち締切前の出走記録が
データ版にある馬は **394頭（29.0%）だけ**。100レース全件で「データ版にある先行出走記録の
数」と「記録上の過去成績ありの数」が**完全に一致**する
（`tmp/keiba-report/verify_rootcause.py` で実測）。

**`horses.csv`（UM）が0行なのは別問題で、より軽い。** UM の列は
`ketto_num, bamei, bamei_kana, birth_date, sex_cd, keiro_cd, hinsyu_cd, del_kubun,
reg_date, del_date` で、**過去成績は1列も入っていない**。過去走は `race_horses.csv`（SE）の
より前のレースの行から引く。UM が効くのは馬名照合と性別・生年の解決だけ。

```bash
# バックテストを回す前にこれをやる。--option 4 ではない
scripts/update_data.py --dataspec RACE --fromdate 20230801000000
```

何年ぶん遡れば足りるかは**未実測**。これをやらずに測った「Jev の価値」は Jev の実力ではない。

### Jev への実支払い

記録に残っている 491 件で **47,012,778 トークン / $1.97**。`--no-save-records` の実行を
含めた推定は **約 76,430,000 トークン / $3.21**（記録ぶんの 1.63 倍）。
**`--no-save-records` でも課金は発生する**（`predict()` が保存判定より前に走る）。
同じ 238 レースに平均 3.34 回投げている。内訳と根拠は `tmp/keiba-report/`。

### 3着以内予想（2026-09-23）

上位n頭（勝率）とは別に、**実際の上位3着に入る馬**を選ぶ系統（案A・案B、`src/keiba/predict/top3*.py`
ほか）を実装し、調整期間・最終評価期間で比較した。設計と結果は
`docs/superpowers/specs/2026-09-23-top3-prediction-design.md` §11〜14（**拘束力のある仕様の続き**）。

- 上の比較結果を出したデータ版は `20260923T115107Z`（約1年ぶん）。`--fromdate` を古くしても
  **option 1 では約1年ぶんしか返らない**。
- **2026-09-24 に5年ぶんのデータ版 `20260924T115403Z` を作った（現在の CURRENT）。**
  `update_data.py --dataspec RACE --fromdate 20210901000000 --option 4`。JRA は
  2021-09〜2026-09-27（2022〜2025年は各3,456レース）。セットアップ取得は
  **スタートキットのダイアログに所有者が「持っていない」→ OK を押す必要がある**。利用キーが
  「試験運用中」の間は -301 が断続的に出ていた。
  - 地方（data_kubun A）・海外（B）のレースも届く（SE の38%）が、`config.DATA_KUBUN_DROP` で
    読み込み時に捨てるので予想には入らない。1989〜2020年の JRA の訂正再配信も約450レース混じる
  - 5年ぶんにすると過去走が揃い、資料の大きさが増える。2026年1〜6月の1,661レースの
    ドライランで **29件（1.7%）が `STATE_MAX_CHARS` を超えた**（最大 52,664 文字）。対処は未決
- 版: `DOSSIER_VERSION` 3 / `TOP3_PROMPT_VERSION` 2 / `TOP3_EVAL_RULES_VERSION` 1。
  `n = 3`（`config.DEFAULT_TOP_N`）。上の比較結果は `DOSSIER_VERSION` 2 のもの。
  3 は 2026-10-17 に収録開始（`coverage_from`）を `fromdate` と `first_hasso_at` の遅いほうに
  直した版で、形は同じ。option 4 の版では訂正再配信（1989年など）のせいで収録開始が古く出て、
  「過去走が打ち切られているかもしれない」の注記が一度も付いていなかった。比較に使った1年版
  （option 1）は `first_hasso_at` の方が遅いので値は変わらない。3 には、先行力の定義文
  （`front_runner_definition`）に4角が無いとき3角・2角を使うことの書き足し（全レースで文が変わる）、
  競馬場が不明なときの同コース同距離の比較不能、コースを特定できない理由文の書き分けも含む。
  どれも 3 で作った記録が1件も無いうち（同じ PR の未マージの変更）に入れたので、版を分けていない
- **最終評価期間 2026-07-01〜09-22 は使用済み**（境界は `data/top3/final_runs.jsonl` に
  固定。最初の `--final` 実行 2026-09-23T13:10:16Z）。同じ境界より後の日付を指定する
  再評価には `--final-rerun-reason` が要り、理由が同ファイルに残る。
- 最終評価100レースの結果（`mean_hits`、的中数の差の95%区間はレース単位・開催日クラスタの
  ブートストラップ）: plan_a − python +0.08 [−0.02, 0.18]（**差は確認できなかった**）、
  **plan_a − winner_same_state_a +0.14 [+0.04, +0.24]**（区間が0を含まない。馬ごとに
  「3着以内か」を聞く方式が、同じリクエストのwinner確率から選ぶより的中数が多かった）、
  plan_b − plan_a −0.07 [−0.15, 0.00]（**差は確認できなかった**、案Bはplan_aの約1.7倍の
  費用）。案B（展開予測を先に聞く）の1段目の的中率は0.30で偶然（≈0.33）と区別できず、
  **展開予測に検出可能な信号は無い**。plan_aのBrierは一様分布の基準を下回る（較正前の値、
  確率の合計は入着頭数より過大）。多重比較の補正はしていない5比較の1つなので示唆にとどまる。
  詳細・調整期間の数値は spec §13〜14。
- **「判断材料不足が減った」と「予測が正しくなった」は別**。今回測ったのは的中数・Brierなど
  後者だけで、`insufficient` 回答の割合そのものはこの評価の対象にしていない。
- コース事実テーブル（`src/keiba/features/course_facts.json`）は 2026-09-24 に
  **JRA10場・26エントリ**になり、データ版の平地 3,384 レースすべてに該当する。
  JV-Data のコース情報（CS レコード、dataspec `COMM`）は option 1 で `-1`、
  option 4 で `-301` となり取れないため、JRA 公式のコース紹介ページから写している。
  残り: 距離ごとのスタート地点（`starts`）は全エントリ空、数値は A コースのものだけ、
  幅員が範囲表記（「25〜27m」など）の場合は省いている。
- 所有者に残っている項目: 案Bの展開予測ステージは上記のとおり信号なし——使うかどうかの判断が残る。

### 血統データ（2026-09-25）

- `data/blood/versions/<id>/` に**レースとは別の系統**で置く（`CURRENT` も別）。
  `update_data.py --kind blood --option 4 --fromdate 19860101000000`（ダイアログ操作が要る）。
  `pedigrees.csv`（SK。3代血統14頭を `sire_num` `dam_sire_num` … の列で）、
  `breeding_horses.csv`（HN）、`lineages.csv`（BT。系統説明の自由文は捨てる）
- **dataspec は `BLDN`。`BLOD` を使わないこと。** BLOD は JV-Data 4.9.0（2023-08）より前の
  形式（繁殖登録番号8桁）のまま 2023-07 作成分で止まっており、仕様書どおりに読むと位置が全部ずれる。
  パーサはレコード長で旧形式を弾く。race 側既定の `DIFF` も同じ問題を抱えている可能性がある（未確認）
- 現在の版 `20260925T043102Z`: SK 427,630 / HN 162,061 / BT 92。2021〜2025年の JRA 出走馬
  27,574頭の **99.92%** で父・母父の名前が引ける。BT は系統の起点の馬にしか付かない（父に直接
  付くのは3.35%）ので、系統は父系をさかのぼって最初に BT がある馬で決める
- 中山・芝中距離の記述統計は `tmp/keiba-report/stats1/report.md`（血統なし。市場の期待との差で
  ほぼ全変数の差が消え、遠征だけが全場で −0.9pp ±0.6 残った）

### 払戻・オッズ（2026-09-26）

- `data/market/versions/<id>/` に**レース・血統とは別の系統**で置く（`CURRENT` も別）。
  `update_data.py --kind market`（dataspec は RACE。HR と O1〜O6 だけを保存）
- ファイル: `payout_races.csv` / `payouts.csv`（HR。組番ごと、100円あたり）、`odds_pools.csv`（賭式ごとの
  発売状況・票数合計）、`odds_tansyo.csv` / `odds_fukusyo.csv` / `odds_wakuren.csv`、
  `odds_umaren.csv.gz` / `odds_wide.csv.gz` / `odds_umatan.csv.gz` / `odds_sanrenpuku.csv.gz` /
  `odds_sanrentan.csv.gz`（大きい表は gzip）。組番は馬番2桁を `-` でつなぐ。馬単・3連単は着順どおり、他は昇順
- **データ区分の意味が RA/SE と違う。** HR は 2（月曜）> 1、O は 5（確定・月曜）> 4（確定）。O の 1〜3 は
  確定前（`config.DATA_KUBUN_PAYOUT_PRIORITY` / `DATA_KUBUN_ODDS_PRIORITY`）。セットアップ取得では HR は全件 2、
  O は 5（中止の 9 が33件）だった
- **確定オッズは締切後にしか分からない。** 期待値で買い目を選ぶ検証に使うと、買う時点で知りえない値で選ぶことになる
- 2026-09-26 に生レコード `data/raw/20260925T172902Z/`（RACE, fromdate 20210901, option 4。`keiba.ingest.rawdump`
  の形式）から `--from-raw` で作った。生レコードで照合済み: 全レコード長が仕様どおり・パースエラー0、O1 の単勝オッズと
  SE の確定単勝オッズが 239,960 頭で全一致、3連単の払戻の組番と SE の1-2-3着が同着なしの 17,416 レースで全一致、
  単勝の払戻とオッズ×100 のずれは1着同着の46件だけ
- `--from-raw DIR` は JV-Link を呼ばずに生レコードから版を作る。ダイアログ操作が要るセットアップ取得を、
  パーサの実装より先に済ませたいときに使う

### 調教（2026-11-08）

- `data/training/versions/<id>/` に**レース・血統・払戻とは別の系統**で置く（`CURRENT` も別）。`slope.csv.gz`（HC 坂路）・
  `wood.csv.gz`（WC ウッドチップ）。タイムは秒（0000・9999 は欠損）、トレセン区分 0:美浦 1:栗東、WC のコース 0:A〜4:E・馬場周り 0:右 1:左
- 取り方: `scripts/dump_raw.py --dataspec SLOP --fromdate 20030101000000 --option 4`（同じく WOOD。**ダイアログで「持っていない」→ OK**）で
  生レコードを取り、`update_data.py --kind training --from-raw <SLOP> --from-raw <WOOD>` で版にする（`--from-raw` は繰り返すと
  fromdate・option が同じ生レコードを1つの版にまとめる）。option 1 は直近1年しか返らない
- 現在の版 `20261108T122115Z`（生レコード `data/raw/20261108T120612Z_SLOP`・`20261108T121715Z_WOOD`）: 坂路 12,009,470 件
  （2003〜2026年）、ウッドチップ 799,828 件（**美浦 2021-07-27・栗東 2021-12-07 以降しか提供されない**）。全レコード長が仕様どおり・
  パースエラー0、ハロン合計 = ラップ + 次のハロン合計が全件一致（坂路 1,125万件・WC 80万件）。データ区分 0（削除）は坂路 6・WC 1 件
- 美浦の坂路は 2004-11-29 以前は 600m 計測（4ハロンが欠損）。美浦 WC は 2000m・栗東 WC は 1800m 計測
- レース前14日以内に記録がある出走馬（中央・結果あり）: 坂路だけで 2013年以降 76〜86%、WC と合わせて 2022年以降 90〜92%。
  **2023年は坂路が 74% に落ちる**（原因は未確認）
- **調教はレースより前の情報なので、特徴量にするときは予想するレースの日より前（前日まで）の調教だけを使うこと**。総合モデルの `t_` 列（2026-11-09）で使用

### 世代レベル（2026-10-04、第1段階）

- 走破タイムから全年齢共通のタイム指数を作り、世代（生まれ年）の強さを測る単体の指標。**予想には組み込んでいない**
  （第2段階で別の仕様）。仕様 `docs/superpowers/specs/2026-10-04-generation-level-design.md`
- `scripts/generation_level.py --as-of YYYYMMDD [--data-dir DIR] [--example-race RACE_ID]`。Jev は呼ばない。
  出力は `data/generation/<as_of>/`
- 基準タイム・馬場差は**古馬戦の1着だけ**から推定する（2歳戦を混ぜると世代の弱さが馬場差に吸収される）
- 2026-10-04 時点の結果（比べた年 2022〜2026、過去の世代は4つだけなので示唆にとどまる）: 今年の3歳の例年比は上位10頭
  +0.40 [+0.08, +0.69]、上位50頭 +0.19 [+0.02, +0.37]、中央値 +0.09 [+0.03, +0.16] で、過去より強い側に出た（区間は0を含まない）。
  見立て（4歳>5歳>3歳）は「例年の差と比べた差」で判定し、3組×3指標の9通りすべて差があるとは言えない（そのままの差
  4歳−3歳 中央値 +1.25 は例年の +1.26 とほぼ同じ＝毎年出る生き残り・斤量の偏り）。年齢曲線（全体）は 4歳前半〜5歳前半でほぼ横ばい、
  最大は 4歳前半 +0.09。区間は物差しを日で推定し直し馬を世代ごとに抽出する手順（点推定は60区間すべての内側）

### 要素別の予想 — 過去での評価（2026-10-11）

- 15要素それぞれを市場（単勝オッズ）の着順モデルに足したときの改善を 2017〜2025年で測った。仕様
  `docs/superpowers/specs/2026-10-11-factor-predictions-design.md` §3〜§5、実装 `src/keiba/factors/`・`src/keiba/evaluate/factor_eval.py`
- `scripts/factor_eval.py --data-dir data/_long`（Jev は呼ばない）。要素の点数は
  `data/factor_eval/factors_<データ版>_<血統版>_<要素の版の印>.pkl` に保存して再利用（`--cache-dir`、`--rebuild`）。
  `--recompute-table-from <古い pkl>` で表の要素7つだけ作り直せる（年ごとの要素の30分以上を省く）。
  2026-10-17 から、元の pkl は `factors_<データ版>_<血統版>_<印>.pkl` の名前で今の版と一致しなければ拒否する
  （旧名 `factors_<データ版>.pkl` は血統版を確かめられないので不可。v2 の実行はこの旧名から作った）。
  指定するとキャッシュがあっても作り直して置き換える。評価年に年ごとの要素が欠けた表は使わない（exit 2）
- **現在の結果は v2 の実行 `data/factor_eval/20261011T143147/`**（データ版 `20261010T155433Z`、評価に使ったレース 29,789、
  除いた 175 は全部「1〜3着が一意でない」）。v1 の実行 `20261011T140120/` は記録として残す。最初の実行
  `20261011T134627/` は年齢・父の芝ダ適性の Δ が壊れていたので使わない
- **v2 にした理由**: 表の要素（騎手・調教師・父の芝ダ・枠順・間隔・馬体重・遠征）の縮小の強さ λ を、v1 は組の中の散らばりを
  1つにまとめたモーメント法で推定していた。A−E の散らばりは組ごとに大きく違うので τ² が小さく出て λ が大きすぎた
  （騎手 2017年 4,760 → v2 1,358、調教師 13,430 → 2,744。2016年の騎手・調教師・父の芝ダは推定できず点数が全部 0）。
  v2 は組ごとの散らばりを引く推定（`cumulative.eb_variance_components`）。ほかの8要素は v1 のままで点数も同じ。
  **v2 は v1 の結果を見た後の変更なので、判定は事後のもの**。これからのレースの記録（仕様 §6）で確かめる
- v2 の結果（Δ ×1000 [95%]、判定は区間の下限 > 0 かつ 9年中7年以上で改善）: 上乗せあり 9要素 —— タイム指数 +6.57 [+5.00, +8.24]、
  相手関係 +5.04 [+3.93, +6.19]、間隔 +2.66 [+1.81, +3.55]、遠征 +0.98 [+0.33, +1.63]、馬体重 +0.95 [+0.40, +1.52]（測れた8年すべて改善）、
  距離適性 +0.87 [+0.31, +1.39]、斤量 +0.74 [+0.31, +1.16]、枠順 +0.63 [+0.02, +1.27]、コース適性 +0.52 [+0.14, +0.92]。
  確認できない 6要素: 父の芝ダ適性 +1.29 [+0.28, +2.33]（区間は0を含まないが改善は 6/9年）・世代レベル +0.15・調教師 −0.07・
  騎手 −0.17・晩成度×年齢 −0.18・年齢 −0.34。**判定は v1 と15要素すべて同じ**（父の芝ダは +0.06 → +1.29、改善 4 → 6年）
- 大きさ: 市場だけのモデルの −対数尤度は1レースあたり 6.0525。最大のタイム指数でも Δ はその 0.108%。15比較の Bonferroni
  （99.67%）の参考区間では枠順・コース適性・父の芝ダの下限が 0 を下回る（判定には使っていない）。
  「上乗せあり」は市場モデルに情報を足せる（検出できる）という意味で、的中が増える・市場に勝てるという意味ではない
- 的中は市場の上位3頭が 1.579 頭/レースで、市場＋要素でも最大 1.581（タイム指数・相手関係）と差はごく小さい（的中には区間なし）
- 測れなかった年（学習か評価の年の z が全部 0。Δ = 0 として平均に入るが改善には数えない。レポートでは「—」）:
  晩成度×年齢 2017・2018年、年齢 2017年、馬体重 2017年（v2 でも 2016年は λ が推定できず点数が全部 0）
- 要素の z は中心化した値の |c| < 1e−9 を 0 とみなし、±4 で切っている（仕様 §4.2 からの逸脱。`factor_eval.zscore`）。
  v2 でも切られる評価の行が多い年が残る: **父の芝ダ 2017年 49.7%、調教師 2017年 23.0%**。原因は、1頭だけの組（n_k < 2）の
  ばらつきを全体の値で埋めている（`cumulative.eb_variance_components` の `fillna(pooled)`）ため 2016年の λ が大きくなること
  （父の芝ダ 8,379。0 で埋めると 461）。**父の芝ダの判定はこの埋め方で入れ替わる**（全体で埋める: +1.29、6/9、確認できない ／
  0 で埋める: +1.89、7/9、上乗せあり）。結果を見た後に選ぶと後付けになるので、今の判定のまま、これからのレースで確かめる。
  v1 で多かった父の芝ダ 2019年（66%）は 2.7%、調教師 2018年（36%）は 5.1% に下がった。
  年 × 要素の割合は `by_year.csv` の `clipped_share`
- 15要素を同時に調べているので偶然の「上乗せあり」が混じりうる（多重比較の補正はしていない）

## 機械学習系（`src/keiba_ml/`、2026-10-16 追加）

開発方針「CatBoost を中心に個別モデルを段階的に作る」の Phase 1（データ基盤）と
Phase 2（血統モデル）。**2026-10-19 に実データで端から端まで確認した**（データセット作成 →
学習 → テスト評価 → 出馬表の予想）。使い方・設計・確認の内容・結果は `docs/ml/README.md` §7〜8。

- **既存モデルとの境界を崩さないこと。** `keiba_ml` → `keiba` は JV-Link 層・データ版の
  場所と読み方・コード表だけを借りる。`keiba` → `keiba_ml` の import は作らない。既存のデータ版
  （`data/versions/` `data/blood/`）には書かない。出力は `data/ml/`
- 依存は `requirements-ml.txt`（catboost / pyarrow。2026-10-19 に `.venv` へ導入済み）。既存のテストはこれ無しで通る
- **血統は既存の BLDN の版（`data/blood/`）を読む**（`data.pedigree_source = "blood"`、既定）。
  `scripts/ml/update_pedigree.py` は UM で補いたいときだけ。BLOD は使わない
- **個別モデルは登録表 `src/keiba_ml/registry.py` で束ねる（2026-10-20）。** モデルごとに違うのは
  特徴量・比較用の基準・未来情報の検算・予想時の表示・要る列だけで、学習・評価・予想の手順
  （`experiment.py`、`scripts/ml/train.py` / `evaluate.py` / `predict.py` / `compare_runs.py`）は共通。
  設定は `configs/ml/<model>.toml`（`[experiment] model` で種類を示す）、出力は `data/ml/runs/<model>/<run_id>/`。
  モデルの足し方は `docs/ml/README.md` §9。`*_pedigree.py` は `--model pedigree` に固定した互換の入口
- 手順（血統の最終モデルは 2026-10-30 から `data/ml/runs/pedigree/20261030_final/10y`。旧 `data/ml/runs/20261019_final/10y`
  は `runs/<model>/` の下に無い）:

  ```bash
  .venv/Scripts/python.exe scripts/ml/build_dataset.py --race-data-dir data/_40y
  .venv/Scripts/python.exe scripts/ml/train.py --model pedigree --years 10      # または --model distance
  .venv/Scripts/python.exe scripts/ml/predict.py --model data/ml/runs/<model>/<run_id>/10y
  ```

- **独立な評価は 2026年（2026-01-04〜10-12、2,636レース）**。`evaluate_pedigree.py` で1回だけ実行した。
  上位3頭の的中数は**血統モデル 0.974 [0.944, 1.000]**、偶然 0.689。父×芝ダ×距離の A/E との差は
  +0.124 [+0.092, +0.156]（対応ありブートストラップ）。ECE 0.0050。市場（オッズ）との比較はしていない。
  **2025年（テスト期間）の 1.0015 は、祖先カテゴリの組と学習期間を選ぶのに使った後の値**なので独立ではない。
  2026年の同じ期間は `holdout_20260101_20261018.json` があるので再評価できない（上書きを拒む）
- **血統モデルの改善（2026-10-30）**: 格・生まれ日、条件を組み合わせた A/E、産駒の走りの質と到達した格、
  父・母・母父**自身**の中央での成績（生まれる前のレースだけ）、生産者の産駒成績、レース内での差と順位を足し、
  YetiRank にした（設定 `pedigree.extended_stats` / `parent_racing` / `breeder_stats` / `race_relative`。コードの既定値は
  off、`configs/ml/pedigree.toml` では on）。2024年までで選び（学習 2013〜2022 / 比較 2024）、**2025年 1.095 [1.069, 1.119]・
  2026年 1.068 [1.038, 1.096]**（旧 1.0015 / 0.974）。**2026年は旧モデルの独立な評価に使ったのと同じ期間**で、新モデルでは
  1回しか測っていないが、同じ期間を2回見たので今後の判断に対しては未使用の期間ではない。
  **生産者は血統ではなく「生まれ」の情報で、入れるかは所有者の判断が残る**。YetiRank と Logloss の差は 2024年では
  +0.010 で決着していない（種の揺れ 0.02 の内側）。YetiRank は確率を出さない（確率が要るなら
  `data/ml/runs/pedigree/20261030_final_logloss/10y`、2025年 1.067・ECE 0.0044）。
  データセットは schema 3（`20261030T035344Z`。`parent_*` と `breeder_code` を追加）。詳細は `docs/ml/README.md` §11。
  目標の「上位3頭に平均2頭」には遠い（市場の上位3頭でも 1.579）
- **総合モデル（2026-10-30、`--model combined`）**: 血統・距離適性に、近走（走りの質・タイム差・上がり・4角・間隔・格）・
  タイム指数・相手関係・騎手・調教師（直近90日も）・直前の条件（斤量・枠・馬体重と増減）を足して1つのモデルにした。
  **オッズ・人気は入れない**。設定 `configs/ml/combined.toml`、特徴量 `features/form.py`・`features/combined.py`。
  データセットは schema 4（`20261030T055155Z`）。最終モデル `data/ml/runs/combined/20261030_final/10y`、
  **2025年 1.510 [1.485, 1.535]・2026年 1.533 [1.503, 1.564]**（参考: 確定オッズの人気順 1.585 / 1.594。2026年は総合モデルでは
  1回だけだが、血統モデルの評価と同じ期間なので今後の判断に対しては未使用ではない）。
  **馬体重と増減（`c_weight` / `c_zogen`）は出馬表の SE に無いので予想時は全頭欠損**（学習時は入っていた。`predict.py` が知らせる。
  発走前の馬体重を取り込むか、2列を外して学習し直すかは所有者の判断。README §12.3）。
  2026-11-01 のレビュー対応（競走中止・失格の走破タイム・4角・上がりを読まない、履歴の開始日の検査 `history_start`、
  距離適性の列の検算）の前の特徴量で最終モデルは学習している（差の大きさは README §12）。
  近走があると血統の上乗せは確認できない。階層ベイズ（縮小の強さの推定・入れ子の部分プーリング）・学習期間20年・深さ8も差なし。
  詳細は `docs/ml/README.md` §12
- **コース適性モデル（2026-11-08、`--model course`）** は「今回のコース（競馬場・回り・内外回り・直線の長さ・坂・遠征）が
  その馬に合うか」だけを見る**独立モデル**（総合モデルには混ぜない）。距離適性と同じく強さは入れない（`tests/ml/test_ml_course.py`）。
  特徴量 `features/course.py`、設定 `configs/ml/course.toml`。データセットは **schema 5**（`track_cd` を足した。現在の CURRENT
  `20261107T221221Z` は 40年版に 2026-10-17〜11-08 の版 `data/_40y/versions/20261107T214702Z` を束ねたもの。`data/_40y/CURRENT` は
  40年版のまま）。最終モデル `data/ml/runs/course/20261108_final/10y`、**2025年 1.171 [1.145, 1.196]・2026年（01-04〜10-18、
  2,706レース。1回だけ）1.186 [1.158, 1.215]**（偶然 0.69）。効いたのは YetiRank・強さで補正した位置取り・遠征などの区分・
  **古い走りほど軽くする減衰（730日）**。4角の位置は強さと相関（−0.47）するのでそのまま入れない（+0.050 の大半が強さだった）。
  **馬場状態は使わない**（前日の出馬表では全頭欠損）。選択の表・不採用の案は `docs/ml/README.md` §13
- **総合モデルの改善（2026-11-08、README §14）**: 近走の深掘り（`x_`。同条件のタイム指数・着順・休み明け・乗り替わりの質・
  展開・3番手との差）とレースレベル（`z_`。前走の出走馬のその後の次走の成績）を `features/form_extra.py` に足した
  （`combined.extra_form` / `race_level`。コードの既定 off、`combined.toml` で on）。未来情報は切り詰め検査
  `form_extra_truncation`（その日より後の行とその日の結果を消して作り直し、一致を見る）で確かめる。
  選択用の区切りでは 2024年 +0.013〜0.019 だったが、**期間外（2025 +0.001・2026 −0.003・2026-10-24〜11-01 −0.009）では
  上乗せを確認できなかった**。最終モデル `data/ml/runs/combined/20261108_final/10y`（2025年 1.511）。
  **馬体重は前日の出馬表に無く、旧モデルは前日予想で 1.536 → 1.515 に落ちていた**。`combined.use_weight = false`
  （`configs/ml/combined_noweight.toml`、最終モデル `20261108_final_noweight/10y`、2025年 1.501）は前日予想の条件で旧モデルより
  +0.009 [−0.007, +0.026]（2026）・+0.052 [−0.017, +0.129]（116レース）。どちらを使うかは所有者の判断。
  **参考: 確定オッズの人気順は 1.56〜1.60 で、モデルを足しても上乗せ +0.001。このデータでは平均2頭に市場でも届かない**。
  コース適性の列は総合モデルでは上乗せなし。2モデルを同じレースで比べるのは `scripts/ml/compare_models.py`（`--blank` で前日予想の条件）
- **総合モデルに調教を追加（2026-11-09、README §15）**: `features/training.py`（`t_`、`combined.training`。レースの日より前の調教だけ）。
  最終モデル 馬体重あり `data/ml/runs/combined/20261109_training_v2/10y`（2025年 1.537・2026年 1.563）、馬体重なし `20261109_training_v2_noweight2/10y`（1.530・1.557）。
  **注意: この表は `training_features` の `known` の修正（未来の調教で既知とみなしていた漏れ。2026-12-12）より前に作られており、
  漏れを含んでいる可能性がある。修正に照らした確認をしていない。下の +0.030 / +0.034 も同じ**
  前回の最終モデルとの差は 2026年 +0.030 / +0.034（区間は0を含まない）。LightGBM・XGBoost・MLP は単体で CatBoost を超えない。目標の平均2頭には未達
- **部分集合への特化と、予想するレースの選択（2026-12-09、`docs/ml/nn_results_20261120.md` 末尾の「結論」）**:
  - **G1・東京・京都に特化した学習は上乗せなし**（NN の微調整・期待的中数の損失・部分集合だけの CatBoost。ウォークフォワード 2019〜2024。`run_ft.py`・`run_cb_sub.py`）。
    2026-11-23 の研究（worktree `g1-venue-study`、`docs/ml/g1_venue_results.md`）の再確認
  - **予想するレースを選ぶ規則**: NN の期待的中数 `eh_n`（種3本）≥ T のレースだけ予想する（`scripts/ml/nn/select_rule.py`、T は学習外の年 wf2019〜2023 だけで決めて
    `data/ml/explore/nn/select_rule.json` に固定。馬体重あり 1.7853、前日条件 1.7938）。約10〜13%（週に約7〜8レース）を選び、未見の 2024 で 2.054 / 2.066（前日条件）、
    前向きの 2026-11-02〜12-06（未使用の 334R）で 2.028（36R）/ 2.034（29R）。年ごとに揺れ（固定の T で 1.92〜2.05）、2020 は 2.0 を割る。同数を頭数順に選ぶより +0.15 前後。
    選ばれるのは約半分が未勝利戦、**G1 は 0**。同じレースの人気順もほぼ同じ的中（市場に勝つ規則ではない）。全レースでは 1.55 のまま
  - **年ごとの安定性（閾値は前の年だけで決める）**: 別の20年（以前の研究の 1996〜2015 年のウォークフォワードの NN、`old_wf_rule.py`）では、目標 2.00（約12%）は
    15年中 4年しか 2.0 に届かず（合算 1.971）、目標 2.10（約5%、週に約2〜3レース）は 15年中 13年で 2.0 以上（合算 2.089 [2.062, 2.115]）。
    今の NN（2020〜2026、`cur_wf_rule.py`。既に見た年なので独立の証拠ではない）では目標 2.00 で 2.025 [2.000, 2.050]（7年中 5年。2020 は 1.905）、2.10 で 2.164（2022〜2026 の 5/5）。
    **安定して平均2頭を求めるなら約5%に絞る**。目標 2.10 を勧めるのは 2.00 の結果を見た後なので、使うかは所有者の判断。G1 は 20年の系統で目標 2.00 のとき 326R 中 4R（京都）、2.05 以上で 0R。
    前日条件も同じ形（目標 2.00 で 7年中 5年、2.10 で 5/5）。東京・京都で会場ごとに閾値を持っても上乗せは確認できない（京都は下がる、東京は差なし。`old_venue_rule.py`）
  - **2026年だけ（01-04〜12-06、`check_2026.py`）**: 全レース 1.570、規則 約12% で 381R 2.066 [2.003, 2.128]、約5% で 145R 2.214（前日条件 2.122 / 2.252）。
    所有者向けのまとめは `docs/ml/report_20261209_top3_goal.md`
  - **全レースの市場の基準**: 締切後の3連複オッズの上位3頭（平地）で全レースの平均は実際 1.575〜1.625（`market_ceiling.py`。上限ではない: 期待値は較正前で、3連複の1プールだけ）。
    今の特徴量と方法では全レースで市場の基準に届かず、市場への上乗せも確認できなかった。全レースで平均2頭には市場の基準より1レースあたり約 +0.4 頭が要る。
    市場の確率を学習の目標に足す（`run_mkt.py`、種5本 −0.003）、NN の学習を 2010 からにする（−0.009）、今日の3系統15本の平均（+0.000）も上乗せなし。
    NN と締切後の市場を 0.5 / 0.5 で混ぜても市場だけとの差は確認できない（−0.0003 [−0.010, +0.010]、`market_mix.py`）。市場の基準でも G1 は期待 1.41・実際 1.41 で、期待 2.0 以上の G1 は無い。
    以前の研究の 2016〜2026 の NN（`base_wf_rule.py`）でも選ぶ規則は同じ形（目標 2.00 で 9年中 7年、2.10 で 8/8）
  - 前向きの検証のデータは `data/_fwd`・`data/_fwd_training`・`data/ml_fwd`・`data/ml/explore/nn_fwd` と、`data/_40y/versions/20261209T031513Z`・
    `data/training/versions/20261209T031542Z_merged`（既存の CURRENT は動かしていない）。`build_table.py`・`build_seq.py` は環境変数 `KEIBA_NN_OUT` などで出力先を変えられる
  - **JV-Link 通常取得の調教データの約3割が完全な重複**（CURRENT `20261122T002314Z` の 11 月分にも。`src/keiba_ml/features/training.py` で除いていない。未修正）
  - **回収率（2026-12-10、`docs/ml/report_20261210_roi_goal.md`）**: NN の P(3着以内) qn ≥ 0.80 の馬の複勝（オッズは使わない）を 2021-09〜2023 で選んで
    固定（`docs/ml/roi_rule_fukusho_qn080.json`）し、2024-01〜2026-12-06 に1回だけ当てて **95.0% [92.0%, 98.1%]、平均 − 2SE 91.9%**（814点）。
    100% は超えない。テスト期間は盲検でない（814点の 82% が固定前に見た集合に入る。見ていない 149点だけでは 92.1% [85.1%, 98.6%]）。
    確定単勝オッズ ≤ 1.5 の複勝でも 94.9% と同水準で、大半は人気馬の偏り。NN の上乗せは同じオッズ帯で +5.0pp [+1.5, +8.5]。
    `roi_final.py` は同じ規則の2回目を拒む（`data/ml/explore/nn/roi_final_runs.jsonl`）。共通部品 `roi_lib.py`（返還は購入額 0、区間は開催日クラスタ）
  - **盲検で回収率 100%（2026-12-10、`docs/ml/report_20261210_roi100_goal.md`）**: 時系列オッズ（速報系 0B41、`JVRTOpen("0B41", "YYYYMMDDJJRR")`、
    ダイアログ不要）を 2019-01〜2026-12-06 の 26,463R ぶん `data/odds_ts/` に取得（`scripts/fetch_odds_ts.py`、約48分。**末尾は確定オッズ（区分 4、発走後）なので使わない**）。
    発走5分前の単勝オッズと NN を条件付きロジットで合成し EV ≥ 1.05 の単勝を買う規則（`scripts/ml/nn/roi_odds.py`）を 2021-09 以降で作って固定し、
    回収率を見ていない 2019-01〜2021-08 に1回だけ当てて **107.4% [97.5%, 118.1%]**（8,520点）。下限 100% は未達、利益はオッズ 10 倍超の側の少数の大穴から（上位10件を除くと 99.0%）。
    NN を除いた基準は 83.5%。複勝・3連複・オッズなしの規則は 100% に届かなかった
  - 上乗せが無かった実験のスクリプト（上に名前の出る `run_cb_sub.py`・`old_venue_rule.py`・`run_mkt.py`・`market_mix.py` など計23本）は削除した。
    結果は `docs/ml/nn_results_20261120.md` に残す。`nnlib.py` の損失 `pl+bce+mkt` は `run_mkt.py` 用で、今は使われない
- **日付を指定して NN で「平均2頭」のレースを出す（2026-12-12、スキル `.claude/skills/nn-race-picks`、設計 `docs/superpowers/specs/2026-12-12-nn-race-picker-design.md`、受け入れ `docs/ml/live_accept_20261212.md`）**:
  `scripts/ml/nn/nn_picks.py --date D [--rebuild]`（保存があれば数秒、無ければ約25〜30分。終了コード 0 正常 / 1 作成失敗・引数の誤り / 2 検査失敗。`--build DIR` は保存を使わず指定の build から予測）、
  `nn_candidate.py --build DIR`（候補のファインチューニングと `report.md`）、`nn_model.py show|list|adopt|rollback`。採用は所有者が明示したときだけ
  - 出力は `data/ml/live/`: `builds/`（取り込み・表・予測）・`picks/<YYYYMMDD>/`（`.json` と `.md`、status ok だけ再利用）・`models/<id>/`（`ref2025_seed{k}.parquet` は CPU の2025年予測で毎回の健全性検査の基準）・`candidates/<id>/report.md`・`active.json`（採用中。今は `ftp_final`）・`history.jsonl`
  - **調教の重複除去は `make_date` 以外の生の全列で判定する**（`training.load_workouts`、キャッシュ `workouts_v4_`）。最初の実装は使う列に絞った後で判定していて、
    時計の無い別々の調教（同じ馬・同じ日の 07:00 と 07:15 など）を消していた。2025年の健全性 |差| 6.7e-3 はこの誤りが原因で、
    「`ftp_final` の学習表に重複があった」という当初の説明は誤り（基の版 `20261108T122115Z` は 2019〜2025年で重複 0、2026-01〜10 も 0。重複は調教日が 2026-11 以降の行だけ
    （基の版の 11月分にも坂路 4,055・ウッド 755。live の統合版では 11-01 以降の約14%）で、作成日だけ違う同じ行）。除去の有無はモデルの記録の `dedupe` に従い `nn_picks.py` が決める（`--no-dedupe` は所有者が指定したときだけ）。
    **`ftp_final` は `dedupe` true**（直した鍵で除いても 2025年の健全性は 3 種とも |差| 0。2026-12-12、build `20261212T073600Z`）。
    前向きの検証（`nn_fwd`）は重複を含んだまま作られているので、除去の有無による 12-06・12-13 の違いは `docs/ml/live_accept_20261212.md` 末尾の追記
  - **`KEIBA_TRAINING_DEDUPE` が未設定なら除かない**（`live_build.py` は全段で "1"/"0" を明示する）。CatBoost の総合モデル（`combined.py`・`registry.py`・`scripts/ml/predict.py` など）の経路は
    重複を除かず、この部品を入れる前と同じ特徴量になる
  - 出走取消・除外は作成時にリアルタイム配信 0B14 から取る（保存済みの出馬表は更新されない）ので、当日朝の `--rebuild` がいちばん検証の条件に近い
    （`--rebuild` は保存済みの予想も build も使わず取り直す）。**取消を出馬表に書く経路は実データでは未確認**（これまでの build の対象日に取消が無かった）。対象日の取消が出馬表のどの馬にも当たらなければ検査の失敗（終了コード 2）。
    保存済みの予想は、モデル・T・重複除去が採用中と同じときだけ再利用する
  - **`training_features` の `known` を as-of に直した（Task 5a、b7ac587）。** コミット済みのコードは調教の表に載っている馬を全部 known と数えており、未来の調教が入る漏れだった。
    CatBoost の総合モデル `20261109_training_v2` の表はこの修正に照らした確認をしていない
  - **既存の CURRENT（`data/*/CURRENT`）と `data/ml/explore/nn/`・`nn_fwd/` には書かない**
- **距離適性モデル（2026-10-20、`--model distance`）** は「今回の距離がその馬に合うか」だけを見る。
  **強さの水準は特徴量に入れない**（強さだけが違う2頭は本人の特徴量が完全に一致する。
  `tests/ml/test_ml_distance.py` が固定）。最初の版は「3着以内に入った距離の平均」の欠損が強さを表して
  いたので捨てた。最終モデル `data/ml/runs/distance/20261020_10y_v2/10y`、2026年（2,636レース）で1回だけ
  評価して的中数 **1.099 [1.072, 1.126]**（偶然 0.689、平均出走距離に近い順の基準 0.760）。
  前走からの距離の変更などに陣営の選択（＝調子）が混じるので、過去成績モデルとは一部重なる。
  詳細は `docs/ml/README.md` §4.4・§10。データセットは schema 2（`20261019T163248Z`。タイム差・馬体重の列を追加）
- **祖先の繁殖登録番号を CatBoost のカテゴリにしない**（`categorical_generations = 0`）。ordered TS は
  本人・近親の過去走を数え（`exclude_self` が効かない）、学習期間の値で固定される。入れると母・母母が
  重要度 30〜40% を占めて35反復前後で過学習し、テストの的中数は 0.889。この判断はテストを見た後のもの
- 産駒成績の特徴量は as-of（レース日より前・本人の過去走を除く）。この規律を外すと
  未来情報や本人の成績が血統モデルに混ざる。`tests/ml/test_ml_features_metrics.py` が固定している
- 学習期間の比較（10/20/30/40年）では差が確認できなかった（40年−10年 +0.005 [−0.016, +0.024]、
  対応ありブートストラップ。`scripts/ml/compare_runs.py --run data/ml/runs/20261019_compare --dataset-id 20261019T060220Z` で出し直せる）。最終モデルは10年。
  40年の比較は Python だけで最大 13.3GB 使う

## 何を作るのか

TypeSafe AI の **Jev** を使った競馬予想システム。**実装言語は Python。**

パイプライン:

```
データ取得 → 数値化（特徴量化）→ state 組み立て → Jev へリクエスト → 統合 → 上位 n 頭
```

最終出力は **上位 n 頭**。次に行われるレースを対象とする。

## Jev とは（ここを外すと設計を間違える）

Jev は TypeSafe AI の **System One モデル**。**文章を生成しない。** 「型付きの答え + 較正済み確率」だけを返す。

- 入力: `state`（判断材料。文字列または dict）と `questions`（質問の辞書）
- 出力: 質問ごとに、あらかじめ型で定義した値と確率
- 返せる答えは渡した選択肢の中だけ。ハルシネーションも型エラーも原理的に起きない
- 1リクエスト内の全質問を **並列評価** する。質問を増やしてもレイテンシはほぼ変わらず、増える費用は質問文のトークン分だけ

### 質問プリミティブ

| 種類 | 用途 | 返り値 |
|---|---|---|
| `Noul` | Yes/No。**確率そのものが欲しいとき**。軸ごとの評価はこれ | `noul`（0–1） |
| `Choice` | 順序のない選択肢から1つ選ぶ。選択肢は最大 255 | `choice`, `probabilities`, `confidence` |
| `Score` | 順序のある段階で評価する（0–4 など） | `score`, `legend`, `probabilities`, `confidence` |

`Score` の `score` は選んだ段階そのものではなく **各段階の確率で重み付けした平均**。

`Choice` の `probabilities` は **選択肢名をキーにした合計 1.0 の辞書**。`confidence` は確率分布の集中度（1つに集中すれば 1.0、散らばるほど低い）。

```python
Choice(
    instructions="Which team should handle this?",
    criteria={               # 選択肢名 -> その説明
        "returns": "Exchanges, wrong or damaged items",
        "shipping": "Delivery status, delays, lost packages",
    },
)
```

**`criteria` の型は質問の種類ごとに違う。ここを間違えると通らない。**

| 種類 | `criteria` の型 | 必須か |
|---|---|---|
| `Noul` | `NoulCriteria(true=..., false=...)` または省略 | 任意 |
| `Choice` | **dict**（選択肢名 -> 説明。説明不要なら値に `None`） | 必須 |
| `Score` | **順序付きのリスト**（0 から順に1段階ずつ説明を並べる） | 必須 |

`Score` は dict ではない。0–4 の5段階にしたいなら **要素5つのリスト**を渡す。

```python
Score(
    instructions="How frustrated the customer appears",
    criteria=[               # [0], [1], [2] ... の順
        "Calm, just stating facts",
        "Frustrated but civil",
        "Very angry, strong language",
    ],
)
```

### 呼び出し方

```bash
pip install typesafe-sdk
```

```python
from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

client = TypeSafeClient()  # 環境変数 TYPESAFE_API_KEY を自動で読む
response = client.system_one(
    state={"race": ...},
    questions={"urgency": Noul(instructions="Is this urgent?")},
)
```

答えは `response.answers[質問名]` のほか、**種類ごとの辞書**から取り出せる:

```python
response.nouls["urgency"].noul            # float 0-1
response.choices["winner"].choice         # 選ばれた選択肢名
response.choices["winner"].probabilities  # {選択肢名: 確率}、合計 1.0
response.choices["winner"].confidence
response.scores["level"].score            # 確率で重み付けした平均
response.usage.input_tokens               # None のことがある
```

`state` は文字列でも dict でもよい（dict はそのまま JSON として送られる）。
`TypeSafeClient` は `with` 文で使える。

- エンドポイント: `POST https://api.typesafe.ai/v1/systemone`
- 認証: 環境変数 `TYPESAFE_API_KEY`（キーは https://console.typesafe.ai/ のダッシュボードで取得）
- モデル: `jev-latest` → `jev-1.13.0`

### 制約

- コンテキスト: 1リクエスト合計 **64k トークン**、うち `state` + 最長の質問で **32k トークン**
- 入力は **テキストのみ**（画像・音声・動画は不可）
- レート: 1,200 req/min、250,000 tokens/sec（予告なく変動しうる）
- 料金: 入力 $0.042 / 1M トークン、**出力は無料**
- **SDK の既定タイムアウトは 10 秒**。第2層で全頭を並列に投げると足りないことがある。
  `src/jev_client.py` では 30 秒にしている
- `RetryPolicy.timeout` は「再試行を含めた総予算」（既定 30 秒）。1回分の timeout より
  短いと最初の試行の途中で打ち切られるので、両方を同時に調整すること

### エラー

SDK はエラーを例外で返す。すべて `TypeSafeError` の派生。

| 例外 | 意味 | 持っている情報 |
|---|---|---|
| `TypeSafeAuthenticationError` | 401。キーが誤り/失効 | `status`, `body` |
| `TypeSafePermissionDeniedError` | 403 | 同上 |
| `TypeSafeRateLimitError` | 429 | `retry_after_ms` |
| `TypeSafeBadRequestError` | 400。state/questions の作り方 | 同上 |
| `TypeSafeUnprocessableEntityError` | 422 | 同上 |
| `TypeSafeInternalServerError` | 5xx | 同上 |
| `TypeSafeAPITimeoutError` | タイムアウト | `timeout` |
| `TypeSafeAPIConnectionError` | 接続不能 | — |
| `TypeSafeAPIResponseValidationError` | 応答が想定の形式でない | `field_path` |

**`TypeSafeAPITimeoutError` は `TypeSafeAPIConnectionError` の派生。**
`except` や分岐の順番を間違えるとタイムアウトを「接続できない」と誤報する。
日本語化は `src/jev_client.py` の `describe_error()` にまとめてある。

## データ取得（JRA-VAN Data Lab）

一次データソースは **JRA-VAN Data Lab**。スクレイピングは JRA-VAN で埋まらない項目が出た場合の **最終手段**であり、既定の経路ではない。

- 利用には データラボ会員登録が必要（月額 2,090円 税込）。初月のみ仮キーで試用できる
- **JV-Link** は COM（ActiveX）コンポーネント。**Windows 専用**。Python からは `pywin32` 経由で叩く

  ```python
  import win32com.client
  jvlink = win32com.client.Dispatch("JVDTLab.JVLink")
  ```

### 現状: 取得できる状態になっている（2026-09-21 実機検証済み）

**64bit Python から JRA-VAN のデータを取得できることを確認済み。** 32bit 回避策は一切不要。

- インストール済み: **JV-Link 5.0.0（64bit）** — `C:\Windows\System32\JVDTLAB\JVDTLab.dll`
  （`C:\Program Files\JRA-VAN\Data Lab`）
- 32bit 版（`C:\Windows\SysWOW64\JVDTLAB\JVDTLab.dll`）も TARGET frontier JV 用に併存。両方動く
- 利用キーは 64bit 側でも有効（実ダウンロードまで確認済み）

検証内容（`JVOpen("RACE", "20260801000000", 1, ...)`）:

| 項目 | 結果 |
|---|---|
| `JVInit` / `JVOpen` | ともに `0` |
| ダウンロード | 151ファイル / 約4秒 |
| 読み出し | 19,439レコード |
| `RA` レース詳細 | 552 — **第1層の state 用** |
| `SE` 馬毎レース情報 | 7,294 — **第2層の state 用** |
| `HR` / `O1`–`O6` / `H1` / `H6` | 各480 |
| `JG` / `WF` | 7,259 / 14（種別の内容は未確認） |

### JV-Link の呼び出し方（SDK の sample1_Python3.14 準拠）

pywin32 は ByRef 出力引数を戻り値のタプルで返す。プレースホルダを渡して受け取る。

```python
import win32com.client

jvlink = win32com.client.Dispatch("JVDTLab.JVLink")
jvlink.JVInit("UNKNOWN")

# out 引数には 0, 0, "" をプレースホルダとして渡し、戻りのタプルで受ける
open_code, read_count, download_count, lastfiletime = jvlink.JVOpen(
    dataspec, fromdate, option, 0, 0, ""
)
#   0 : 正常 /  -1 : 該当データなし / 他 : エラー

while jvlink.JVStatus() < download_count:   # ダウンロード進捗
    ...

ret, text, _size, fname = jvlink.JVRead("", 110000, "")
#  >0  : text にレコード1件（ret は cp932 のバイト長。_size は渡した値のまま）
#  -1  : ファイル切替
#   0  : EOF
#  <-1 : エラー
raw = text.encode("cp932")   # len(raw) == ret を確かめる

jvlink.JVClose()
```

- **`JVGets` は使わない（2026-09-24 実測）。** 公式サンプルは `JVGets` だが、pywin32 経由では
  呼ぶたびに約110KB（バッファ長ぶん）漏れ、`JVClose` しても戻らない。5年分のセットアップ取得
  （数十万件）では黙ってメモリを使い切って落ちる。`JVRead` なら漏れない
- **`JVRead` は読んだ時点のコンソール出力コードページで文字列にする。** 65001（UTF-8）だと
  日本語が欧文として化ける。`jvlink.read_open_dataspec()` が読む間だけ 932 に切り替えている。
  cp932 に戻したバイト列は `JVGets` の結果（末尾の NUL を除く）と全件一致することを確認済み
- **レコードは cp932。** 固定長の位置はバイト単位なので、デコードは `records.py` 側で行う
- **option 3/4（セットアップ）では「スタートキット（CD/DVD-ROM）」のダイアログが出る。**
  option 4 でも出る。**「持っていない」を選んで OK** を所有者に押してもらう必要がある
  （「持っている」のままだと -501、放置・異常終了の直後は -301 がしばらく続く）
- レコード種別は先頭2バイト（`RA` / `SE` / `HR` / `O1` …）
- `JVOpen` の `option` は型ライブラリ上 **`VT_UINT`**。このため **VBScript からは呼べない**
  （「型が一致しません」で落ちる）。Python なら問題ない

### SDK の中身（`vendor/jravan-sdk-500-64bit/`）

`https://jra-van.jp/dlb/sdv/sdk/JVDTLABSDK500_64bit.zip` からログイン不要で取得できた（27MB）。

| 用途 | パス（`vendor/jravan-sdk-500-64bit/` 以下） |
|---|---|
| JV-Data 構造体（Python） | `JV-Data構造体/Python版/JVData_Struct.py` |
| 公式 Python サンプル | `サンプルプログラム/sample1_Python3.14/` |
| JV-Data 仕様書 | `ドキュメント/JV-Data仕様書_4.9.0.1.pdf` |
| JV-Link IF 仕様書 | `ドキュメント/JV-Linkインターフェース仕様書_4.9.0.1(Win).pdf` |
| 64bit インストーラ | `JV-Link/JV-Link.exe` |

### 参考

- SDK 配布とドキュメント: https://developer.jra-van.jp/t/topic/45
- 開発者コミュニティ（エラーコードの実例が集まっている）: https://developer.jra-van.jp/
- Data Lab. 概要: https://jra-van.jp/dlb/

### スクレイピングを使う場合（最終手段）

- 対象サイトの利用規約を必ず先に確認する。競馬情報サイトは自動取得を禁じているところが多い
- JRA-VAN から取得したデータは再配布不可

## 予想アーキテクチャ

### リクエストを分ける基準は「軸」ではなく「state の粒度」

Jev は1リクエスト内の全質問を並列評価するので、**同じ state に対する質問はまとめたほうが安くて速い**。
公式の検証では 13問を1リクエストにまとめて **12.2倍安く・10倍速く**、しかも答えは個別に送った場合と同一だった。state を送り直す分が丸ごと無駄になるため。

したがってリクエストは「距離の質問」「会場の質問」のように **軸で割らない**。**state が変わるところで割る。**

### 第1層: レース単位（1レースにつき1リクエスト）

`state` = 出走全頭の数値サマリ

```python
questions={
    "winner": Choice(
        instructions="このレースで最も勝ちやすいのはどの馬か",
        criteria={"1": "<1番の特徴>", "2": "<2番の特徴>", ...},  # 馬番 -> 特徴
    )
}
```

`probabilities` が合計 1.0 の辞書で返るため、**この1回で全頭の勝率分布が手に入る**。上位 n 頭という目的に最短で効く。選択肢は最大 255 なのでフルゲート18頭でも余裕。

### 第2層: 馬単位（出走頭数分。並列実行する）

`state` = その馬1頭分の詳細な数値

```python
questions={
    "distance_fit":  Noul(instructions="この距離で好走できるか"),
    "venue_travel":  Noul(instructions="所属トレセンから開催会場への輸送負担が不利に働くか"),
    # 軸を足すときはここに1行足す
}
```

**軸は全部ここにまとめる。軸ごとにリクエストを分けない。**
馬ごとには別リクエストになるので、`ThreadPoolExecutor` などで並列に投げる（公式の re-ranking クックブックも同じやり方）。

#### 軸「輸送負担」の扱い（決定済み）

見たいのは **輸送が長いと馬に負担がかかる**という効果。したがって起点は牧場ではなく、**実際に輸送が発生する所属トレセン（美浦 / 栗東）** とする。

実装時に検討しておくこと:

- **単純な距離だけでは負担を表しきれない。** 北海道開催（札幌・函館）などは現地に事前滞在するのが一般的で、
  当日輸送とは負担の質が違う。「距離」と「当日輸送か滞在か」を分けて `state` に入れるか、質問文で区別する
- **負担の結果は馬体重の増減に現れやすい。** JRA-VAN に馬体重があるので、過去の長距離輸送時に体重を大きく
  減らした馬かどうかを `state` に入れる価値がある

### 第3層: 統合（Jev は使わない。ただの Python）

1. 各軸を 0–1 に正規化する（`Noul` はそのまま 0–1。`Score` を 0–4 で使ったならコード側で 4 で割る）
2. 重み付き和で馬ごとの合計スコアを出す
3. 第1層の勝率と合成する
4. 降順に並べて **上位 n 頭**

```python
total = (w_race * race_prob[horse]) + (w_dist * distance_fit) + (w_venue * venue_travel)
```

重みは Jev ではなく **自分のコードで持つ**。最終スコアの内訳が常に見えるので、予想が外れたときモデルの作り直しではなく重みの調整で対応できる。
**軸の追加が「第2層に質問を1行、重みを1つ」で済む構造を保つこと。**

## ビルド / テスト / 実行

venv は `.venv`（Python 3.13.3 / 64bit）。コマンドは `.venv` の python を明示して使う。

```bash
# 依存（初回のみ）
.venv/Scripts/python.exe -m pip install -r requirements.txt

# テスト全体（2026-12-10 実行: 1819 passed。catboost を入れると skip は 0）
.venv/Scripts/python.exe -m pytest

# テスト1件だけ
.venv/Scripts/python.exe -m pytest tests/test_jev_client.py::<テスト関数名>

# Jev への疎通確認（.env に TYPESAFE_API_KEY が必要）
.venv/Scripts/python.exe scripts/smoke_test.py

# 3着内予想: 1レース分の資料を書き出す（課金なし。API を呼ばない）
.venv/Scripts/python.exe scripts/dossier.py --race-id <race_id>

# 3着内予想: state の大きさを測るだけ（課金なし）
.venv/Scripts/python.exe scripts/backtest_top3.py --from <YYYYMMDD> --to <YYYYMMDD> \
    --tuning-until <YYYYMMDD> --dry-run

# 3着内予想: 課金あり（所有者の承認を得てから）。--methods は明示する
.venv/Scripts/python.exe scripts/backtest_top3.py --from <YYYYMMDD> --to <YYYYMMDD> \
    --tuning-until <YYYYMMDD> --methods python,plan_a,plan_b --limit 100
```

`--methods` を省略すると既定は `python`（Jev を使わない基準）のみで、**課金は発生しない**。
案A・案Bを走らせるときは `--methods` に `plan_a` / `plan_b` を明示すること。

PowerShell ではパス区切りが `.venv\Scripts\python.exe`。

`pytest.ini` が `pythonpath = src` / `testpaths = tests` を設定しているので、`src/` は
インストールせずに import できる。

`requirements.txt` には JRA-VAN 用の `pywin32`（`sys_platform == "win32"` マーカー付き）も含まれる。
`.venv` の python から JV-Link を `Dispatch` してデータを読めることは 2026-09-21 に確認済み。

## 参考リンク

- ドキュメント: https://docs.typesafe.ai/ （全ページ索引: https://docs.typesafe.ai/llms.txt）
- Composite scoring: https://docs.typesafe.ai/patterns/composite-scoring.md
- Parallel questions: https://docs.typesafe.ai/cookbooks/parallel_questions.md
- Re-ranking: https://docs.typesafe.ai/cookbooks/rerank_typesafe.md
- Confidence: https://docs.typesafe.ai/confidence.md
- モデルの苦手分野: https://docs.typesafe.ai/model-jaggedness/jev-1.13.md （未読。実装前に目を通すこと）
- Claude Code 用の agent skill: `claude plugin marketplace add typesafe-ai/skills` → `claude plugin install typesafe@typesafe-ai`

> 上記の Jev 仕様は 2026-09-21 に `typesafe-sdk` 0.7.0 の実物と照合済み。
> 照合で判明した当初の誤りは本ファイルに反映してある（`Score` の `criteria` はリスト、
> 答えは `response.nouls` / `response.choices` / `response.scores` から取り出す、
> 例外は `TypeSafeError` 系）。**実 API への接続も 2026-09-21 に確認済み**
> （`scripts/smoke_test.py` が `jev-1.13.0` から応答を得て exit 0）。

## 決まったこと（当初の未確定事項）

- ~~**数値化の方法**~~ — dict の `state`。形式は仕様 §7
- ~~**軸の一覧**~~ — 5軸（距離適性 / コース・馬場適性 / 相対能力 / 現在の状態 / 輸送負担）。仕様 §8.3
- ~~**重みの決め方**~~ — 条件付きロジットの最尤推定（`scripts/fit_weights.py`）。過去レースで最適化する
- ~~**n の値**~~ — 既定3（`config.DEFAULT_TOP_N`）
- ~~**`TYPESAFE_API_KEY`**~~ — 取得済み。`.env` に置く（`.env.example` 参照）
- ~~**第1層と第2層のスケールの揃え方**~~ — **レース内 softmax（条件付きロジット）で解決した**。
  分母がそのレースの出走馬だけなので、8頭でも18頭でも釣り合いが変わらない。仕様 §10

## 未解決のまま残っていること

- **第1層の確率が 0.01 刻みで返る。** 13〜18頭立てでは大半の馬が 0.00 になり、
  `logit_layer1` は clip 後に同値になるのでそれらの馬を区別しない。較正で確率の質は
  救えるが、第1層の分解能そのものは上がらない
- **順位の技量が偶然と区別できない。** 100レースでは検出力が足りない（上位3頭の的中率の
  標準誤差が約4.7pp）。判断するなら数千レース規模が要る
- **`config.TIE_BAND` は第1層の尺度でしか測っていない。** model 尺度で同程度を判定するには
  その尺度で測り直すこと（現状は重みがあるとき同程度の判定を行わない）
- ~~**較正の適用が未配線**~~ — 2026-09-23 に配線した。較正マップを持つ重みで model の
  順位を出す実行では `calibrated_win_prob` が埋まり、`data_quality.calibration` に
  再正規化前の合計・1.0 からのずれ・定義域・端に張り付いた馬番が残る（仕様 §11.2）。
  **順位には使わない。利用者にも見せない**（仕様 §10.3 を改訂）
- **出荷する重み `20260922T135009Z` の性能が未測定。** 上の性能表は退避済みの
  `20260922T130614Z`（`prompt_version=1`、現行コードの `check_compatible()` が拒否する）で
  測ったもの。出荷重みでバックテストを走らせた実行が1本も無い
- **`recent_margin_runs_used_missing` は全 6,529 行で 0 の定数列**なのに
  `dropped_features` が空。「落ちた列 0」を美点として読むと誤る
- ~~**Jev に送った state と質問文が記録に無い**~~ — 2026-09-23 に配線した。
  `data/prompts/<YYYYMM>/<record_id>.json` に**送った物そのもの**（再生成ではない）を
  保存する。`predict.py` / `backtest.py` の `--save-prompts`（既定 ON）。
  18頭のレースで 244KB、100レースの実行で 15〜25MB 程度
- ~~**`EntryRow.changed_after_entry` が `"00000"` を「変更あり」と読む**~~ — 2026-09-23 に
  修正した。`models.py`（既存の版を救う）と `ingest/records.py`（将来の版を救う）の
  両方を直し、docstring と仕様 §4.1.2 の虚偽の不変条件も訂正した。
  実測で注記は **1,358 → 12 頭**（偽 1,346 = 99.1% が消えた）。送る文字数は
  **577,850 文字（4.09%）減**——偽の注記は第2層の state にも入るので、
  1レースあたり (1 + 頭数) 回ぶん送られていた
- **`stay_status` を渡す本番コードが存在しない。** `derive.transport()` の既定値
  `"unknown"` が全頭に入る（渡しているのは `tests/test_derive.py` だけ）。
  `transport_concern` が 99.97% `insufficient` な要因の1つ。ただし P(concern) は
  過去の輸送実績と減量歴に単調に反応しているので、これ単独が律速ではない
