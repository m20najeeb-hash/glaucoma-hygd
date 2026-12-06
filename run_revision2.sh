#!/usr/bin/env bash
# run_revision2.sh -- second-round revision analyses (steps 21-26). Resumable; re-run after an interruption.
set -euo pipefail
mkdir -p results/revision
exec > >(tee -a results/revision/run_revision2_log.txt) 2>&1
python scripts/21_shortcut_external.py
python scripts/26_retrain_variants.py --check-disc-only
python scripts/24_foundation_extra.py
python scripts/25_retfound_finetune.py
python scripts/23_adaptation_ensemble.py
python scripts/26_retrain_variants.py --variants disc_crop matched res512
python scripts/22_fewshot_stats.py
