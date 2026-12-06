# run_revision2.ps1 -- second-round revision analyses (steps 21-26), in a safe order.
# Every long step is resumable: if the laptop stops, run this file again and finished work is skipped.
# Log: results\revision\run_revision2_log.txt
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path results\revision | Out-Null
Start-Transcript -Path results\revision\run_revision2_log.txt -Append | Out-Null
function Step($msg, $cmd) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan; Invoke-Expression $cmd; if ($LASTEXITCODE -ne 0) { throw "Failed: $msg" } }
try {
  Step "21 acquisition model on ORIGA / PAPILA (CPU, ~10 min)"        "python scripts/21_shortcut_external.py"
  Step "26a optic-disc localisation check (CPU, ~5 min)"               "python scripts/26_retrain_variants.py --check-disc-only"
  Step "24 DINOv2 / ViT-L probes (~20 min)"                             "python scripts/24_foundation_extra.py"
  Step "25 RETFound partial fine-tuning (~2 h)"                         "python scripts/25_retfound_finetune.py"
  Step "23 few-shot adaptation of the whole ensemble (~6-8 h)"          "python scripts/23_adaptation_ensemble.py"
  Step "26 retraining: disc crop, matched subset, 512 px (~8 h)"        "python scripts/26_retrain_variants.py --variants disc_crop matched res512"
  Step "22 few-shot statistics without pseudo-replication (~15 min)"   "python scripts/22_fewshot_stats.py"
} finally { Stop-Transcript | Out-Null }
