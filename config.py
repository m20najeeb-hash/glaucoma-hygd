"""
config.py -- the ONLY file you need to edit before running the pipeline.

All paths can be absolute or relative to the repository root.
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------
# Data (not distributed with this repository -- see README, "Data")
# ----------------------------------------------------------------------------
HYGD_LABELS_CSV = os.path.join(ROOT, "data", "HYGD", "Labels.csv")
HYGD_IMAGES_DIR = os.path.join(ROOT, "data", "HYGD", "Images")
PAPILA_ROOT = os.path.join(ROOT, "data", "PAPILA")          # contains ClinicalData/ and FundusImages/
ORIGA_LABELS_CSV = os.path.join(ROOT, "data", "ORIGA", "OrigaList.csv")
ORIGA_IMAGES_DIR = os.path.join(ROOT, "data", "ORIGA", "Images")
ORIGA_MASKS_DIR = os.path.join(ROOT, "data", "ORIGA", "Masks")

# Example for the original project folder on Windows (uncomment and adapt):
HYGD_LABELS_CSV  = r"E:\pd_project\Labels.csv"
HYGD_IMAGES_DIR  = r"E:\pd_project\Images"
PAPILA_ROOT      = r"E:\pd_project\PapilaData"
ORIGA_LABELS_CSV = r"E:\pd_project\ORIGA\OrigaList.csv"
ORIGA_IMAGES_DIR = r"E:\pd_project\ORIGA\Images"
ORIGA_MASKS_DIR  = r"E:\pd_project\ORIGA\Masks"

# ----------------------------------------------------------------------------
# Trained models: one directory per seed, each holding checkpoints/<backbone>_fold<k>/best_model.pt
# Seed 42 is the reference run used for every detailed analysis.
# ----------------------------------------------------------------------------
RUNS = {
    42: os.path.join(ROOT, "runs", "seed42"),
    123: os.path.join(ROOT, "runs", "seed123"),
    2024: os.path.join(ROOT, "runs", "seed2024"),
}
# Example for the original project folder:
RUNS = {42: r"E:\pd_project\output2", 123: r"E:\pd_project\output3_seed123", 2024: r"E:\pd_project\output4_seed2024"}
REFERENCE_SEED = 42

# Everything the evaluation scripts write goes here
RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "figures")

# ----------------------------------------------------------------------------
# Hyper-parameters (as used in the paper; do not change if you want to reproduce it)
# ----------------------------------------------------------------------------
TRAIN = {
    "backbones": ["resnet50", "efficientnet_b3"],
    "n_folds": 5,
    "img_size": 384,
    "batch_size": 16,
    "epochs": 40,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "dropout": 0.3,
    "patience": 8,
    "test_size": 0.20,
    "border_shrink_ratio": 0.88,
    "num_workers": 0,            # keep 0 on Windows
    "use_mixup": True,
    "mixup_alpha": 0.2,
    "use_focal_loss": True,
    "focal_gamma": 2.0,
    "use_tta": True,
    "target_sensitivity": 0.95,
    "monitor_threshold": 0.5,
}

EVAL = {
    "n_bootstrap": 2000,
    "bootstrap_seed": 42,
    "ece_bins": 10,
    "n_color_reference_samples": 100,   # HYGD images used for colour matching of external data
}

# Single-fold retraining used for the Mixup / domain-randomisation ablation (Table 3b)
ABLATION_RETRAIN = {
    "fold": 0, "epochs": 20, "patience": 6, "lr": 1e-4, "weight_decay": 1e-4, "seed": 42,
}

# Adaptation experiments on PAPILA (Tables 6-7, Fig. 2)
ADAPTATION = {
    "source_run": "resnet50_fold0",
    "eval_fraction": 0.40,
    "calib_fractions": [0.20, 0.35, 0.50],
    "n_repeats": 5,
    "modes": ["zero_shot", "bn_only", "head_only", "block_head_bnfrozen", "block_head_bntrain"],
    "ft_epochs": 15,
    "ft_lr": 5e-5,
    "ft_lr_head_only": 1e-3,
    "ft_weight_decay": 1e-4,
    "ft_batch_size": 8,
    "seed": 42,
}


def run_dir(seed=REFERENCE_SEED):
    return RUNS[seed]


def checkpoints_dir(seed=REFERENCE_SEED):
    return os.path.join(RUNS[seed], "checkpoints")


def results_path(*parts):
    p = os.path.join(RESULTS_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p
