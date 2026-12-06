"""
02_evaluate_internal.py -- internal (HYGD) evaluation of one trained ensemble.

Reproduces recompute_v5_fixed.py: reloads the 10 checkpoints (no training),
rebuilds out-of-fold (OOF) predictions on the development set, calibrates the
image- and patient-level thresholds on the OOF predictions (target sensitivity
95%), and evaluates the held-out test set with the full 10-model ensemble + TTA.

Paper: Table 1 (seed 42), Table 2 (all seeds), Table 4 (quality strata, seed 42).

Usage:
    python scripts/02_evaluate_internal.py --seed 42
Outputs: results/internal/seed<seed>/
"""
import os
import sys
import glob
import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.common import (HYGDDataset, get_eval_transforms, predict_probs, find_threshold_for_sensitivity,
                         load_ensemble_member, make_deterministic)
from hygd.stats import full_report, quality_stratified_report, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=config.REFERENCE_SEED)
    args = ap.parse_args()

    tr, ev = config.TRAIN, config.EVAL
    out_dir = os.path.join(config.RESULTS_DIR, "internal", f"seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    make_deterministic()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(os.path.join(config.RUNS[args.seed], "labels_with_splits.csv"))
    run_dirs = sorted(glob.glob(os.path.join(config.checkpoints_dir(args.seed), "*_fold*")))
    assert len(run_dirs) == 10, f"expected 10 checkpoints, found {len(run_dirs)} in {config.checkpoints_dir(args.seed)}"
    print(f"Seed {args.seed}: {len(run_dirs)} checkpoints, device={device}")

    # ---- out-of-fold predictions (each dev image is predicted by the two models whose fold held it out)
    oof_parts, img_size = [], None
    for rd in run_dirs:
        backbone, fold = os.path.basename(rd).rsplit("_fold", 1)
        model, _, _, ckpt = load_ensemble_member(rd, tr["dropout"], device)
        img_size = ckpt["img_size"]
        val_df = df[(df["split"] == "dev") & (df["fold"] == int(fold))].reset_index(drop=True)
        loader = DataLoader(HYGDDataset(val_df, config.HYGD_IMAGES_DIR, get_eval_transforms(img_size),
                                        tr["border_shrink_ratio"]),
                            batch_size=tr["batch_size"], shuffle=False, num_workers=tr["num_workers"])
        p = predict_probs(model, loader, device, tr["use_tta"])
        p["backbone"], p["fold"] = backbone, int(fold)
        oof_parts.append(p)
        print(f"  OOF {os.path.basename(rd)}: n={len(p)}")
    oof = pd.concat(oof_parts, ignore_index=True)
    oof.to_csv(os.path.join(out_dir, "oof_predictions_per_model.csv"), index=False)
    oof_image = oof.groupby(["patient", "image_name"], as_index=False).agg(label=("label", "first"), prob=("prob", "mean"))
    oof_patient = oof_image.groupby("patient", as_index=False).agg(label=("label", "first"), prob=("prob", "mean"))
    oof_image.to_csv(os.path.join(out_dir, "oof_predictions_image_level.csv"), index=False)
    oof_patient.to_csv(os.path.join(out_dir, "oof_predictions_patient_level.csv"), index=False)

    thr_img = find_threshold_for_sensitivity(oof_image["label"], oof_image["prob"], tr["target_sensitivity"])
    thr_pat = find_threshold_for_sensitivity(oof_patient["label"], oof_patient["prob"], tr["target_sensitivity"])
    print(f"Calibrated thresholds: image {thr_img:.4f}, patient {thr_pat:.4f}")

    # ---- held-out test set, full ensemble + TTA
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    loader = DataLoader(HYGDDataset(test_df, config.HYGD_IMAGES_DIR, get_eval_transforms(img_size),
                                    tr["border_shrink_ratio"]),
                        batch_size=tr["batch_size"], shuffle=False, num_workers=tr["num_workers"])
    per_model, ref = {}, None
    for rd in run_dirs:
        model, _, _, _ = load_ensemble_member(rd, tr["dropout"], device)
        p = predict_probs(model, loader, device, tr["use_tta"]).sort_values("image_name").reset_index(drop=True)
        per_model[os.path.basename(rd)] = p["prob"].values
        if ref is None:
            ref = p[["image_name", "patient", "label"]].copy()
    pm = ref.copy()
    for k, v in per_model.items():
        pm[k] = v
    pm["ensemble"] = np.mean(list(per_model.values()), axis=0)
    pm.to_csv(os.path.join(out_dir, "test_predictions_per_model.csv"), index=False)

    test_image = ref.assign(prob=pm["ensemble"].values)
    test_patient = test_image.groupby("patient", as_index=False).agg(label=("label", "first"), prob=("prob", "mean"))
    test_image.to_csv(os.path.join(out_dir, "test_predictions_image_level.csv"), index=False)
    test_patient.to_csv(os.path.join(out_dir, "test_predictions_patient_level.csv"), index=False)
    print(f"Test: {len(test_image)} images, {len(test_patient)} patients")

    nb, bs = ev["n_bootstrap"], ev["bootstrap_seed"]
    metrics = {
        "seed": args.seed,
        "calibrated_image_threshold": thr_img,
        "calibrated_patient_threshold": thr_pat,
        "n_test_images": int(len(test_image)), "n_test_patients": int(len(test_patient)),
        "oof_dev_image_level": full_report(oof_image["label"], oof_image["prob"], thr_img, "Dev (OOF) image-level", nb, bs, out_dir),
        "oof_dev_patient_level": full_report(oof_patient["label"], oof_patient["prob"], thr_pat, "Dev (OOF) patient-level", nb, bs, out_dir),
        "test_image_level": full_report(test_image["label"], test_image["prob"], thr_img, "Test image-level", nb, bs, out_dir),
        "test_patient_level": full_report(test_patient["label"], test_patient["prob"], thr_pat, "Test patient-level", nb, bs, out_dir),
    }
    save_json(metrics, os.path.join(out_dir, "metrics.json"))
    quality_stratified_report(test_image, config.HYGD_LABELS_CSV, out_dir)   # Table 4 (threshold 0.5)
    print(f"\nDone -> {out_dir}")


if __name__ == "__main__":
    main()
