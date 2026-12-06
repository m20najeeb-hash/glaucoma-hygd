# run_revision.ps1 -- analyses added in the revision (steps 13-17) and the updated figures.
# Needs the results of run_all.ps1 (steps 02-10) to exist already. Log: results\revision\run_revision_log.txt
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path results\revision | Out-Null
Start-Transcript -Path results\revision\run_revision_log.txt -Force | Out-Null
function Step($msg, $cmd) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan; Invoke-Expression $cmd; if ($LASTEXITCODE -ne 0) { throw "Failed: $msg" } }
try {
  Step "13 duplicate screen"                    "python scripts/13_duplicate_screen.py"
  Step "15 calibration and uncertainty extras"  "python scripts/15_calibration_extra.py"
  Step "16 acquisition-shortcut analysis"       "python scripts/16_shortcut_analysis.py"
  Step "17 PAPILA expert-contour CDR"           "python scripts/17_papila_cdr.py"
  Step "14 ImageNet-start few-shot baseline (1-2 h)" "python scripts/14_imagenet_baseline.py"
  Step "18 training summary"                  "python scripts/18_training_summary.py"
  Step "11 figures"                             "python scripts/11_make_figures.py"
  Write-Host "`n=== 12 verification ===" -ForegroundColor Cyan
  python scripts/12_verify_results.py
} finally { Stop-Transcript | Out-Null }
