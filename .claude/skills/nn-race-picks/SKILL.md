---
name: nn-race-picks
description: 日付を指定して、NN で平均2頭が見込めるレース（eh_n ≥ T）と上位3頭を出す。候補モデルの作成・採用・戻しも。「12/13 の該当レース」「明日の NN の予想」「候補モデルを作って」などで使う。
---

# NN で「平均2頭」のレースを拾う

所有者は日本語話者。出力・説明は日本語。設計は `docs/superpowers/specs/2026-12-12-nn-race-picker-design.md`。

実行は **PowerShell ツール**で、作業ディレクトリ `E:/開発/house_racing` から
`.venv\Scripts\python.exe scripts/ml/nn/<script>.py ...` の形で行う。

## 日付の予想を出す

1. 日付を `YYYY-MM-DD` にそろえる。「明日」「日曜」などは今日の日付から解く。
2. 実行する:

   ```powershell
   .venv\Scripts\python.exe scripts/ml/nn/nn_picks.py --date 2026-12-13
   ```

   - 保存（`data/ml/live/picks/<YYYYMMDD>/`）があり、status が ok で、モデル・T・調教の重複除去が採用中のモデルと同じなら
     数秒で出る。JV-Link は呼ばない。
   - 保存が無い・使えないときは新しく作る（使えない理由が1行出る）。**約25〜30分**かかるので、先に所有者に伝え、
     **バックグラウンドで実行して完了を待つ**（途中で打ち切らない）。
   - 終了コード: 0 正常 / 1 取り込み・作成の失敗・引数の誤り / 2 検査の失敗（失敗した結果は出さない。メッセージをそのまま伝える。
     対象日の取消・除外が出馬表の馬に当たらないときも 2）。
   - `--build <build のディレクトリ>` は作成済みの build から予測する（保存済みの予想は使わない。日付・重複除去が合わない build は拒む。
     `--rebuild` とは一緒に使えない）。所有者が build を指定したときだけ使う。
3. 標準出力に出る予想の Markdown 本文を**そのまま**見せる。要約や言い換えをしない。
   新しく作ったときは最後の行「保存: …」が出る。これは `.json` のパスで、同じ名前の `.md` が隣にある（`picks/<YYYYMMDD>/latest` が最新の名前）。
4. 「作り直して」「当日の取消を反映して」と言われたら `--rebuild` を付ける（約30分）。`--rebuild` は保存済みの予想も
   以前の build も使わず、取り込みからやり直す。
   出走取消・除外は作成時にリアルタイム配信（0B14）から取るので、**開催日の朝に作り直した結果がいちばん検証の条件に近い**。
   前日に作った保存は当日朝の取消を知らない。そう添える。

## 添える注意

- 該当レースの的中の平均は約2頭だが、年ごとに 1.9〜2.1 で揺れる。
- G1 はほぼ選ばれない。
- 買い目・回収率は扱わない（聞かれたら対象外と答える）。
- 該当なしの日、開催のない日は、そのまま正常な結果として伝える。

## 候補モデル（ファインチューニング）

```powershell
.venv\Scripts\python.exe scripts/ml/nn/nn_candidate.py --build <build のディレクトリ> [--holdout-weeks 12]
.venv\Scripts\python.exe scripts/ml/nn/nn_model.py show      # 採用中のモデル
.venv\Scripts\python.exe scripts/ml/nn/nn_model.py list      # 一覧
```

- 学習に時間がかかるのでバックグラウンドで実行する。`--smoke` は動作確認用の小さな設定で、採用の対象にならない。
- できたら `data/ml/live/candidates/<id>/report.md` を**そのまま**見せる。区間が広く差は確認できないことが多い、と添える。
- **`nn_model.py adopt` / `rollback` は、所有者が明示的に頼んだときだけ実行する。** 自分から勧めて実行しない。
  採用は `adopt <id> --reason <理由>`、戻すのは `rollback`（戻り先が smoke のモデルなら拒まれる。`--force` は所有者が指定したときだけ）。
  健全性 2025 を通った記録の無い候補は採用できない。
- **`--force`（smoke 候補の採用）と `--no-dedupe` は、自分の判断で付けない。** 所有者が指定したときだけ。
  調教の重複除去（作成日だけ違う同じ調教の行を1つにする）の有無は、採用中のモデルの記録（`dedupe`）に従って自動で決まる
  （`ftp_final` は `dedupe` true なので除く）。

## 触らないもの

`data/*/CURRENT`、`data/ml/explore/nn/`、`data/ml/explore/nn_fwd/`。
