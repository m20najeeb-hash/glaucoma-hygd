# Glaucoma detection on the Hillel Yaffe Glaucoma Dataset: leakage-free evaluation and external validation

Code for the manuscript *"[Manuscript title]"* ([Authors], [Journal], [Year]).

The pipeline trains a 10-model ensemble (5 patient-grouped folds × ResNet50 / EfficientNet-B3)
on HYGD, evaluates it on a held-out patient-level test set over three random seeds, and tests
transfer to PAPILA and ORIGA (zero-shot, label-free BatchNorm adaptation and few-shot
fine-tuning), with calibration, ablation, Grad-CAM and shortcut analyses.

## 1. Installation

Python 3.12, an NVIDIA GPU with ≥ 4 GB memory (results were produced on a GTX 1050 Ti, CUDA 11.8).

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/macOS: source venv/bin/activate)
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## 2. Data

The datasets are not redistributed here; download them from their sources and edit the
paths at the top of `config.py`.

| Dataset | Source | Expected layout |
|---|---|---|
| HYGD v1.1.0 | PhysioNet, doi:10.13026/m92s-0z95 | `Labels.csv`, `Images/*.jpg` |
| PAPILA | Kovalyk et al., *Sci. Data* 2022 (figshare) | `ClinicalData/patient_data_od.xlsx`, `ClinicalData/patient_data_os.xlsx`, `FundusImages/*.jpg` |
| PAPILA contours | `ExpertsSegmentations` from the PAPILA release (step 17) | `<PAPILA>/ExpertsSegmentations/Contours/*.txt` |
| ORIGA | ORIGA-light release (we used a Kaggle redistribution) | `OrigaList.csv`, `Images/*.jpg`, `Masks/*.png` |

## 3. Trained models

`config.RUNS` points to one folder per seed, each containing `labels_with_splits.csv` and
`checkpoints/<backbone>_fold<k>/best_model.pt` (10 checkpoints per seed).
Checkpoints: [link to the archived checkpoints, e.g. Zenodo DOI].

## 4. Reproducing the paper

`run_all.ps1` (Windows) or `run_all.sh` runs every step below from the checkpoints and finishes
with `12_verify_results.py`, which compares each reproduced number with the value printed in the
paper (`expected_results.json`) and reports PASS / FAIL.

| Step | Script | Paper item | Output (in `results/`) | GPU | Time* |
|---|---|---|---|---|---|
| 02 | `02_evaluate_internal.py --seed S` | Table 1, Table 4 | `internal/seedS/` | yes | ~5 min/seed |
| 03 | `03_multiseed_summary.py` | Table 2 | `table2_multiseed.json` | no | s |
| 04 | `04_ablation.py [--retrain]` | Table 3a [3b] | `ablation/` | no [yes, ~1-2 h] | s |
| 05 | `05_external_zero_shot.py` | Table 5 | `external/` | yes | ~20 min |
| 06 | `06_cdr_baselines.py [--hygd]` | Table 8, Sec. 3.9, Sec. 5.3 | `cdr/` | no | ~2 min |
| 07 | `07_adaptation.py` | Tables 6–7, Fig. 2 | `adaptation/` | yes | ~1–1.5 h |
| 08 | `08_supplementary_stats.py` | Sec. 4.1 (clustered CIs), Table 5 row 2, Table 9 | `supplementary_stats.json` | no | ~1 min |
| 09 | `09_gradcam.py` | Fig. 1, Sec. 4.5 | `gradcam/` | yes | ~2 min |
| 10 | `10_dataset_audit.py` | Sec. 3.1, 4.2, 4.5 | `dataset_audit.json` | no | ~1 min |
| 13 | `13_duplicate_screen.py` | duplicate images across patient IDs | `revision/duplicates/` | no | ~2 min |
| 14 | `14_imagenet_baseline.py` | few-shot adaptation from ImageNet weights | `revision/imagenet_baseline/` | yes | ~1–2 h |
| 15 | `15_calibration_extra.py` | calibration slope/intercept, recalibration, clustered PAPILA CIs | `revision/calibration_extra.json` | no | ~1 min |
| 16 | `16_shortcut_analysis.py` | acquisition-feature shortcut analysis | `revision/shortcut/` | no | ~3 min |
| 17 | `17_papila_cdr.py` | expert-contour CDR on PAPILA | `revision/papila_cdr/` | no | ~2 min |
| 18 | `18_training_summary.py` | training details (epochs, parameters, versions) | `revision/training_summary.json` | no | s |
| 11 | `11_make_figures.py` | all figures | `../figures/` | no | s |
| 12 | `12_verify_results.py` | — | `verification_report.csv` | no | s |

\*GTX 1050 Ti.

Steps that only re-run inference or statistics reproduce the paper's numbers exactly (cuDNN is
set to deterministic mode). Two parts involve training and therefore vary slightly between runs:
the Table 3b retraining (`04_ablation.py --retrain`, reported as a range over two retrainings and
marked INFO by the verifier) and the few-shot fine-tuning in step 07 (Table 7; the paper reports the values of the released-code run, and repeat runs differ by up to about 0.02 AUC, so these checks use a tolerance of 0.02). Without `--retrain`, the four Table 3b checks are reported as MISSING; this is expected.

## 5. Retraining from scratch

```bash
python scripts/01_train.py --seed 42      # then 123 and 2024; ~4-6 h per seed on a GTX 1050 Ti
```

GPU training is not bit-for-bit repeatable, so retrained models give slightly different numbers
(the three seeds in Table 2 show the expected size of this variation).

## 6. Repository layout

```
config.py                 paths and hyper-parameters (the only file to edit)
hygd/common.py            data loading, patient-level splits, transforms, models, training loop
hygd/external.py          PAPILA/ORIGA loading and external-image preprocessing
hygd/stats.py             Wilson/bootstrap/clustered intervals, DeLong, calibration
hygd/ablation_retrain.py  single-fold retraining for Table 3b
scripts/01-12             pipeline steps (see table above)
expected_results.json     every number reported in the paper, used by step 12
```

## 7. Citation

[BibTeX of the paper]

Please also cite HYGD (Abramovich et al., PhysioNet 2026; GONet, IEEE TBME 2026), PAPILA and ORIGA.

## Licence

Code: MIT (see `LICENSE`). Datasets remain under their own licences.
