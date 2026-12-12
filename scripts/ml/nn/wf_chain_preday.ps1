# 前日条件（馬体重と当日の馬場状態に依存する16列を外す。seqx_final_preday2 と同じ列）の全体モデルを
# ウォークフォワード 2019〜2024（wfp<年>）と最終の区切り（ftp_final）で学習する。部分集合の微調整はしない。
# 使い方: powershell -File scripts/ml/nn/wf_chain_preday.ps1
# run_ft.py が失敗した（終了コードが 0 でない）ところで止める
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
$drop = "c_weight,c_zogen,x_weight_vs_mean,baba_cd,st_S_ae_top3_going,st_S_log_n_going,st_D_ae_top3_going,st_D_log_n_going,st_DS_ae_top3_going,st_DS_log_n_going,st_SS_ae_top3_going,st_SS_log_n_going,stx_S_ae_sdg,stx_DS_ae_sdg,rel_stx_S_ae_sdg_diff,rel_stx_S_ae_sdg_pct"
foreach ($y in 2019, 2020, 2021, 2022, 2023, 2024) {
    & .venv\Scripts\python.exe scripts/ml/nn/run_ft.py --name "wfp$y" --seeds 0,1,2 --test-year $y --subsets= --drop-prefix $drop 2>&1 |
        Out-File -FilePath "data/ml/explore/nn/wfp$y.out" -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw "failed wfp$y (exit $LASTEXITCODE). data/ml/explore/nn/wfp$y.out を見る" }
    "done wfp$y $(Get-Date -Format HH:mm)"
}
& .venv\Scripts\python.exe scripts/ml/nn/run_ft.py --name "ftp_final" --seeds 0,1,2 --subsets= --drop-prefix $drop 2>&1 |
    Out-File -FilePath "data/ml/explore/nn/ftp_final.out" -Encoding utf8
if ($LASTEXITCODE -ne 0) { throw "failed ftp_final (exit $LASTEXITCODE). data/ml/explore/nn/ftp_final.out を見る" }
"done ftp_final $(Get-Date -Format HH:mm)"
