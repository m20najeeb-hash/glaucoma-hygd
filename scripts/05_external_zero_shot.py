"""
05_external_zero_shot.py -- Table 5: zero-shot external validation on PAPILA and ORIGA.

Reproduces the zero-shot parts of papila_rerun_final_ensemble.py and
origa_external_validation_ensemble.py: all 10 seed-42 models, flip TTA,
external images cropped to the fundus circle, colour-matched to HYGD statistics
(100 randomly sampled HYGD images, seed 42) and border-masked, then thresholded
at the HYGD-calibrated image-level threshold.

Usage:
    python scripts/05_external_zero_shot.py
Outputs: results/external/  (papila_predictions.csv, origa_predictions.csv, zero_shot_metrics.json)
Time: ~15-25 min on a GTX 1050 Ti.
"""
import os
import sys
import json
import glob

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.common import load_ensemble_member, make_deterministic, LABEL_MAP
from hygd.external import (build_papila_df, build_origa_df, compute_reference_color_stats,
                           load_and_preprocess, predict_one_model)
from hygd.stats import full_report, save_json


def main():
    tr, ev = config.TRAIN, config.EVAL
    out_dir = os.path.join(config.RESULTS_DIR, "external")
    os.makedirs(out_dir, exist_ok=True)
    make_deterministic()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(os.path.join(config.RESULTS_DIR, "internal", f"seed{config.REFERENCE_SEED}", "metrics.json")) as f:
        thr = json.load(f)["calibrated_image_threshold"]
    print(f"HYGD-calibrated image threshold: {thr:.4f}")

    ref_mean, ref_std, n_used = compute_reference_color_stats(config.HYGD_IMAGES_DIR, ev["n_color_reference_samples"])
    print(f"Colour reference from {n_used} HYGD images: mean={ref_mean.round(1)} std={ref_std.round(1)}")

    models, img_size = [], None
    for rd in sorted(glob.glob(os.path.join(config.checkpoints_dir(config.REFERENCE_SEED), "*_fold*"))):
        m, _, _, ckpt = load_ensemble_member(rd, tr["dropout"], device)
        models.append(m)
        img_size = ckpt["img_size"]
    print(f"Loaded {len(models)} models")

    results = {"threshold": thr, "n_models": len(models)}

    # ---- PAPILA (per eye)
    papila = build_papila_df(config.PAPILA_ROOT)
    img_dir = os.path.join(config.PAPILA_ROOT, "FundusImages")
    rows = []
    for i, r in papila.iterrows():
        t = load_and_preprocess(os.path.join(img_dir, r["Image Name"]), img_size, tr["border_shrink_ratio"], ref_mean, ref_std)
        prob = float(np.mean([predict_one_model(m, t, device, tr["use_tta"]) for m in models]))
        rows.append({"image_name": r["Image Name"], "patient": int(r["Patient"]), "label": LABEL_MAP[r["Label"]], "prob": prob})
        if (i + 1) % 100 == 0:
            print(f"  PAPILA {i + 1}/{len(papila)}")
    pap = pd.DataFrame(rows)
    pap.to_csv(os.path.join(out_dir, "papila_predictions.csv"), index=False)
    results["papila_per_eye"] = full_report(pap["label"], pap["prob"], thr, "PAPILA zero-shot per eye",
                                            ev["n_bootstrap"], ev["bootstrap_seed"], out_dir)

    # ---- ORIGA
    origa = build_origa_df(config.ORIGA_LABELS_CSV, config.ORIGA_IMAGES_DIR)
    rows = []
    for i, r in origa.iterrows():
        t = load_and_preprocess(r["image_path"], img_size, tr["border_shrink_ratio"], ref_mean, ref_std)
        prob = float(np.mean([predict_one_model(m, t, device, tr["use_tta"]) for m in models]))
        rows.append({"image_name": r["Filename"], "label": int(r["label"]), "prob": prob})
        if (i + 1) % 100 == 0:
            print(f"  ORIGA {i + 1}/{len(origa)}")
    org = pd.DataFrame(rows)
    org.to_csv(os.path.join(out_dir, "origa_predictions.csv"), index=False)
    results["origa"] = full_report(org["label"], org["prob"], thr, "ORIGA zero-shot",
                                   ev["n_bootstrap"], ev["bootstrap_seed"], out_dir)

    save_json(results, os.path.join(out_dir, "zero_shot_metrics.json"))
    print(f"\nDone -> {out_dir}")


if __name__ == "__main__":
    main()
