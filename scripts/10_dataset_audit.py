"""
10_dataset_audit.py -- dataset descriptors and the acquisition-shortcut analysis.

  * HYGD composition (Section 3.1): images, patients, classes, images per patient,
    quality-score range.
  * Split composition for every seed (Section 4.2): test images, patients, largest
    number of images contributed by one test patient.
  * Image width vs diagnosis (Section 4.5): GON+ share per 50-px width bucket
    (as in bucket_rounded.py), AUC of image width alone as a "classifier", and the
    final ensemble's test performance inside each width bucket.

Needs: Labels.csv + HYGD images; results/internal/seed42/ for the last part.
Usage:
    python scripts/10_dataset_audit.py
Output: results/dataset_audit.json
"""
import os
import sys
import json

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.stats import save_json


def main():
    df = pd.read_csv(config.HYGD_LABELS_CSV)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    per_pat = df.groupby("Patient").size()
    q = df["Quality Score"]
    out = {"hygd": {
        "n_images": int(len(df)), "n_patients": int(df["Patient"].nunique()),
        "n_gon_pos": int((df["Label"] == "GON+").sum()), "n_gon_neg": int((df["Label"] == "GON-").sum()),
        "images_per_patient_mean": float(per_pat.mean()), "images_per_patient_min": int(per_pat.min()),
        "images_per_patient_max": int(per_pat.max()),
        "quality_min": float(q.min()), "quality_max": float(q.max()),
        "quality_mean": float(q.mean()), "quality_sd": float(q.std(ddof=1)),
    }}
    print("HYGD:", out["hygd"])

    out["splits"] = {}
    for seed, rd in config.RUNS.items():
        p = os.path.join(rd, "labels_with_splits.csv")
        if not os.path.exists(p):
            continue
        s = pd.read_csv(p)
        t = s[s["split"] == "test"]
        out["splits"][str(seed)] = {
            "test_images": int(len(t)), "test_patients": int(t["Patient"].nunique()),
            "test_gon_neg_images": int((t["Label"] == "GON-").sum()),
            "test_gon_neg_patients": int(t[t["Label"] == "GON-"]["Patient"].nunique()),
            "dev_images": int((s["split"] == "dev").sum()), "dev_patients": int(s[s["split"] == "dev"]["Patient"].nunique()),
            "max_images_one_test_patient": int(t.groupby("Patient").size().max()),
        }
        print(f"seed {seed}: {out['splits'][str(seed)]}")

    # ---- image width vs label
    widths = []
    for name in df["Image Name"]:
        with Image.open(os.path.join(config.HYGD_IMAGES_DIR, name)) as im:
            widths.append(im.size[0])
    df["width"] = widths
    df["y"] = (df["Label"] == "GON+").astype(int)
    df["width_bucket"] = (df["width"] // 50) * 50
    df.loc[df["width_bucket"] >= 1950, "width_bucket"] = 1950          # ">= 1950 px" pooled, as in the paper
    buckets = []
    for b, g in df.groupby("width_bucket"):
        label = f"{b}-{b + 49} px" if b < 1950 else ">= 1950 px"
        buckets.append({"bucket": label, "n": int(len(g)), "gon_pos_pct": float(100 * g["y"].mean())})
        print(f"  width {label:12s} n={len(g):3d}  GON+ {100 * g['y'].mean():.1f}%")
    out["width_vs_label"] = {"buckets": buckets, "auc_width_alone": float(roc_auc_score(df["y"], df["width"])),
                             "width_min": int(df["width"].min()), "width_max": int(df["width"].max())}
    print(f"  AUC of image width alone: {out['width_vs_label']['auc_width_alone']:.3f}")

    # ---- final ensemble inside each width bucket (seed-42 test set)
    idir = os.path.join(config.RESULTS_DIR, "internal", f"seed{config.REFERENCE_SEED}")
    tp = os.path.join(idir, "test_predictions_image_level.csv")
    if os.path.exists(tp):
        with open(os.path.join(idir, "metrics.json")) as f:
            thr = json.load(f)["calibrated_image_threshold"]
        t = pd.read_csv(tp).merge(df[["Image Name", "width_bucket"]], left_on="image_name", right_on="Image Name")
        rows = []
        for b, g in t.groupby("width_bucket"):
            y, p = g["label"].astype(int), g["prob"]
            rows.append({"bucket": int(b), "n": int(len(g)), "gon_pos_pct": float(100 * y.mean()),
                         "majority_baseline_acc": float(max(y.mean(), 1 - y.mean())),
                         "acc_calibrated_thr": float(accuracy_score(y, (p >= thr).astype(int))),
                         "acc_0.5": float(accuracy_score(y, (p >= 0.5).astype(int))),
                         "auc": float(roc_auc_score(y, p)) if y.nunique() == 2 else None})
            print(f"  test bucket {b}: {rows[-1]}")
        out["ensemble_by_width_test"] = rows
    save_json(out, os.path.join(config.RESULTS_DIR, "dataset_audit.json"))
    print(f"Saved -> {os.path.join(config.RESULTS_DIR, 'dataset_audit.json')}")


if __name__ == "__main__":
    main()
