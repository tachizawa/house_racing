# 出馬表と出走取消の JV-Link での届き方（調査 2026-12-12）

取得: `scripts/update_data.py --kind race --fromdate 20261205000000 --option 1 --data-dir data/ml/live/probe`（2026-12-12 11:51 JST）。
版 `data/ml/live/probe/versions/20261212T025126Z`。RA 144 / SE 1,910。DIFF は「該当データなし」。

## 結論: 未確認

12-12（今日・36レース・482行）と 12-13（明日・36レース・492行）のどちらにも **取消の馬は見つからなかった**
（`result_ijyo_cd` はすべて 0。`umaban == "00"` の行もない）。(a)(b)(c) のどれかは判定できない。
JRA の公表との突き合わせはしていない（取消の行がデータに無く、突き合わせる対象が無い）。
1回目で観察できなかったので、**12-13 朝・最初のレース前の2回目の取得は所有者に残す**。
それでも見つからなければ Task 3 だけで出荷し、出力に「取消の反映は未確認」と書く（`scratch_verified: false`）。

## 出馬表の行の届き方

| 項目 | 12-12（今日） | 12-13（明日） |
|---|---|---|
| RA / SE の `data_kubun` | すべて 2（36 / 482） | すべて 2（36 / 492） |
| `make_date` | 20261211 | 20261212 |
| `toroku_tosu` と SE の行数 | 全36レースで一致 | 全36レースで一致 |
| `syusso_tosu` | **全レース 0**（出馬表では未確定） | 全レース 0 |
| `nyusen_tosu` | 0 | 0 |
| `result_ijyo_cd` | 0 のみ | 0 のみ |

- 12-12 の午前のレース（09:55 発走など、取得時点で発走済み）も `data_kubun` 2 のまま。結果（区分 7）は未着。
  比較用に 12-06 は区分 7（36レース）。
- 出馬表では取消の行が **消えているのか、そもそも取消が無かったのか** は区別できない（行数は `toroku_tosu` と一致）。
- `syusso_tosu` が 0 のため、出走頭数は `syusso_tosu` ではなく SE の行数（= `toroku_tosu`）を仮に使う。
  ただし取消で行が消えるかはこの確認では分からない（上の行）。
  （後の決定: 取消・除外はリアルタイム配信 0B14 で別に取って出馬表の行に書き、頭数は取消を書いた後の行から数える。
  `live_build.py`・`races.py`。取消のある日での実データの確認はまだ）

## 出馬表の行（`data_kubun` 2）で空の結果列

`race_horses.csv`（SE）で全行が NaN（空）: `result_kakutei_jyuni` / `result_time_sec` / `result_margin_sec` /
`result_jyuni_1c` / `result_jyuni_2c` / `result_jyuni_3c` / `result_jyuni_4c` / `result_last_3f_sec` /
`result_haron_l4_sec` / `result_ba_taijyu_kg` / `result_zogen_sa_kg` / `result_odds` / `result_ninki`
（ほかに `futan_before_kg` / `kisyu_code_before` も空）。

**空ではなく 0 が入る列**（「結果を消す」検査では 0 に揃えること）: `result_ijyo_cd` = `0`、
`result_dochaku_kubun` = `0`、`result_dochaku_tosu` = `0`。
`races.csv` 側は `syusso_tosu` = 0、`nyusen_tosu` = 0、`race_name` は条件戦で空（特別戦のみ名前あり）。
