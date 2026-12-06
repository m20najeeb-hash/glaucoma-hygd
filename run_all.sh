#!/usr/bin/env bash
# run_all.sh -- reproduce every result in the paper from the trained checkpoints (Linux/macOS).
set -euo pipefail
for s in 42 123 2024; do python scripts/02_evaluate_internal.py --seed "$s"; done
python scripts/03_multiseed_summary.py
python scripts/04_ablation.py
python scripts/05_external_zero_shot.py
python scripts/06_cdr_baselines.py --hygd
python scripts/07_adaptation.py
python scripts/08_supplementary_stats.py
python scripts/09_gradcam.py
python scripts/10_dataset_audit.py
python scripts/11_make_figures.py
python scripts/12_verify_results.py
