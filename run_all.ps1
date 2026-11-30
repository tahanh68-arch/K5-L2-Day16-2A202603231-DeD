param([string]$DataDir = (Join-Path $PSScriptRoot 'data_kitti_raw'))
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
function Run-Python {
    param([Parameter(ValueFromRemainingArguments=$true)][string[]]$PythonArgs)
    & python @PythonArgs
    if ($LASTEXITCODE -ne 0) { throw "Python failed: $PythonArgs" }
}
Run-Python src/00_download_kitti.py --out $DataDir
Run-Python src/01_index_features.py --dataset kitti --data $DataDir --model yolo26m.pt
Run-Python src/01b_resnet18_embed.py
Run-Python src/02_pairs_and_review.py
Run-Python src/02b_holdout_sample.py
Run-Python src/03_dedup_coverage.py
Run-Python src/04_holdout_eval_and_gap.py
Run-Python src/06_export_submission.py
Run-Python src/07_validate_submission.py
