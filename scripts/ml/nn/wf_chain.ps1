# ウォークフォワード（テスト年 2019〜2023、種0〜2）を順に流す。
# 使い方: powershell -File scripts/ml/nn/wf_chain.ps1
# run_ft.py が失敗した（終了コードが 0 でない）年があれば、そこで止める
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
$years = if ($args.Count) { $args } else { 2019, 2020, 2021, 2022, 2023 }
foreach ($y in $years) {
    & .venv\Scripts\python.exe scripts/ml/nn/run_ft.py --name "wf$y" --seeds 0,1,2 --test-year $y 2>&1 |
        Out-File -FilePath "data/ml/explore/nn/wf$y.out" -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw "failed wf$y (exit $LASTEXITCODE). data/ml/explore/nn/wf$y.out を見る" }
    "done $y $(Get-Date -Format HH:mm)"
}
