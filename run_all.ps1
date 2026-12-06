# run_all.ps1 -- reproduce every result in the paper from the trained checkpoints (Windows PowerShell).
# Training is NOT re-run here; see README ("Retraining") for scripts/01_train.py.
$ErrorActionPreference = "Stop"
function Step($msg, $cmd) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan; Invoke-Expression $cmd; if ($LASTEXITCODE -ne 0) { throw "Failed: $msg" } }

Step "02 internal evaluation, seed 42"    "python scripts/02_evaluate_internal.py --seed 42"
Step "02 internal evaluation, seed 123"   "python scripts/02_evaluate_internal.py --seed 123"
Step "02 internal evaluation, seed 2024"  "python scripts/02_evaluate_internal.py --seed 2024"
Step "03 multi-seed summary (Table 2)"    "python scripts/03_multiseed_summary.py"
Step "04 ablation, composition (Table 3a)" "python scripts/04_ablation.py"
Step "05 external zero-shot (Table 5)"    "python scripts/05_external_zero_shot.py"
Step "06 CDR baselines (Table 8)"         "python scripts/06_cdr_baselines.py --hygd"
Step "07 adaptation (Tables 6-7)"         "python scripts/07_adaptation.py"
Step "08 supplementary statistics"        "python scripts/08_supplementary_stats.py"
Step "09 Grad-CAM"                        "python scripts/09_gradcam.py"
Step "10 dataset audit"                   "python scripts/10_dataset_audit.py"
Step "13 duplicate screen"                "python scripts/13_duplicate_screen.py"
Step "14 ImageNet-start baseline"         "python scripts/14_imagenet_baseline.py"
Step "15 calibration extras"              "python scripts/15_calibration_extra.py"
Step "16 acquisition-shortcut analysis"   "python scripts/16_shortcut_analysis.py"
Step "17 PAPILA expert-contour CDR"       "python scripts/17_papila_cdr.py"
Step "11 figures"                         "python scripts/11_make_figures.py"
Write-Host "`n=== 12 verification against the paper ===" -ForegroundColor Cyan
python scripts/12_verify_results.py
