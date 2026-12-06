"""
06_cdr_baselines.py -- cup-to-disc ratio (CDR) baselines.

Part 1 (ORIGA, Table 8 and Section 3.9): vertical CDR from ORIGA's expert disc/cup
masks (0 background, 1 disc, 2 cup), threshold calibrated on Set A and tested on
Set B and vice versa, pooled AUC; plus agreement between the mask-derived CDR and
the CDR column of OrigaList.csv. Code from origa_cdr_real_baseline.py and
final_checks.py (part C).

Part 2 (--hygd, Section 5.3): heuristic brightness-based CDR on HYGD (no masks
exist for HYGD); threshold chosen on the dev set. Code from cdr_baseline.py.

Usage:
    python scripts/06_cdr_baselines.py           # ORIGA
    python scripts/06_cdr_baselines.py --hygd    # ORIGA + HYGD heuristic
Outputs: results/cdr/
"""
import os
import sys
import math
import argparse

import cv2
import numpy as np
import pandas as pd
from scipy import stats as sps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, accuracy_score, confusion_matrix,
                             classification_report, matthews_corrcoef)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.stats import wilson_ci, save_json


# ---------------- ORIGA (origa_cdr_real_baseline.py) ----------------
def compute_vertical_cdr_from_mask(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        return None
    disc = (mask >= 1)
    cup = (mask == 2)
    if disc.sum() == 0 or cup.sum() == 0:
        return None
    disc_rows = np.where(disc.any(axis=1))[0]
    cup_rows = np.where(cup.any(axis=1))[0]
    if len(disc_rows) == 0 or len(cup_rows) == 0:
        return None
    disc_height = disc_rows.max() - disc_rows.min() + 1
    cup_height = cup_rows.max() - cup_rows.min() + 1
    if disc_height <= 0:
        return None
    return float(np.clip(cup_height / disc_height, 0.0, 1.0))


def find_best_threshold(labels, cdrs):
    thresholds = np.linspace(np.nanmin(cdrs), np.nanmax(cdrs), 300)
    best_t, best_mcc = 0.5, -1.0
    for t in thresholds:
        pred = (cdrs >= t).astype(int)
        mcc = matthews_corrcoef(labels, pred)
        if mcc > best_mcc:
            best_mcc, best_t = mcc, t
    return float(best_t), float(best_mcc)


def report(y_true, y_score, threshold, label):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)
    auc = roc_auc_score(y_true, y_score)
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    sens_lo, sens_hi = wilson_ci(int(tp), int(tp + fn))
    spec_lo, spec_hi = wilson_ci(int(tn), int(tn + fp))

    print(f"\n=== {label} (threshold={threshold:.4f}, N={len(y_true)}) ===")
    print(f"AUC:         {auc:.4f}")
    print(f"Accuracy:    {acc:.4f}")
    print(f"Sensitivity: {sens:.4f}  (Wilson 95% CI: {sens_lo:.4f}-{sens_hi:.4f})")
    print(f"Specificity: {spec:.4f}  (Wilson 95% CI: {spec_lo:.4f}-{spec_hi:.4f})")
    print(f"MCC:         {mcc:.4f}")
    print(classification_report(y_true, y_pred, target_names=["GON-", "GON+"], digits=4, zero_division=0))

    return {"auc": float(auc), "accuracy": float(acc), "mcc": float(mcc),
            "sensitivity": float(sens), "specificity": float(spec)}


def origa_main(cfg):
    df = pd.read_csv(cfg["labels_csv"])
    df["label"] = df["Glaucoma"].astype(int)

    print("Computing real CDR from ground-truth masks...")
    cdrs, failed = [], 0
    for _, row in df.iterrows():
        mask_name = os.path.splitext(row["Filename"])[0] + ".png"
        mask_path = os.path.join(cfg["masks_dir"], mask_name)
        cdr = compute_vertical_cdr_from_mask(mask_path)
        if cdr is None:
            failed += 1
        cdrs.append(cdr)
    df["cdr"] = cdrs
    print(f"CDR computed for {len(df) - failed}/{len(df)} images ({failed} failed -- missing mask or empty region)")

    df_valid = df.dropna(subset=["cdr"])
    df_valid.to_csv(os.path.join(cfg["out_dir"], "origa_cdr_values.csv"), index=False)

    set_a = df_valid[df_valid["Set"] == "A"]
    set_b = df_valid[df_valid["Set"] == "B"]
    print(f"\nSet A: {len(set_a)} images | Set B: {len(set_b)} images")

    results = {}

    # Direction 1: calibrate on A, test on B
    t_a, mcc_a = find_best_threshold(set_a["label"].values, set_a["cdr"].values)
    print(f"\nThreshold calibrated on Set A (max MCC): {t_a:.4f} (train MCC={mcc_a:.4f})")
    results["calibrate_A_test_B"] = report(set_b["label"], set_b["cdr"], t_a, "CDR: calibrate on A, test on B")

    # Direction 2: calibrate on B, test on A
    t_b, mcc_b = find_best_threshold(set_b["label"].values, set_b["cdr"].values)
    print(f"\nThreshold calibrated on Set B (max MCC): {t_b:.4f} (train MCC={mcc_b:.4f})")
    results["calibrate_B_test_A"] = report(set_a["label"], set_a["cdr"], t_b, "CDR: calibrate on B, test on A")

    # Pooled: threshold-independent AUC across all valid ORIGA images (most informative single number)
    pooled_auc = roc_auc_score(df_valid["label"], df_valid["cdr"])
    print(f"\n=== Pooled CDR AUC across all {len(df_valid)} valid ORIGA images: {pooled_auc:.4f} ===")
    results["pooled_auc_all_origa"] = float(pooled_auc)
    results["mask_failure_count"] = int(failed)

    save_json(results, os.path.join(cfg["out_dir"], "origa_cdr_real_results.json"))

    print(f"\nDone. Saved -> {os.path.join(cfg['out_dir'], 'origa_cdr_real_results.json')}")


def origa_agreement(cfg):
    """Mask-derived CDR vs the CDR column of OrigaList.csv (final_checks.py part C)."""
    d = pd.read_csv(os.path.join(cfg["out_dir"], "origa_cdr_values.csv"))
    exp_cols = [c for c in d.columns if "cdr" in c.lower() and c != "cdr"]
    if not exp_cols:
        print("No CDR column found in OrigaList.csv -- agreement check skipped")
        return {}
    exp = exp_cols[0]
    d = d.dropna(subset=["cdr", exp])
    r, _ = sps.pearsonr(d["cdr"], d[exp])
    res = {"expert_column": exp, "n": int(len(d)), "pearson_r": float(r),
           "mean_abs_diff": float(np.mean(np.abs(d["cdr"] - d[exp]))),
           "auc_mask_cdr": float(roc_auc_score(d["label"], d["cdr"])),
           "auc_label_file_cdr": float(roc_auc_score(d["label"], d[exp]))}
    if "Eye" in d.columns:
        res["eye_counts"] = {str(k): int(v) for k, v in d["Eye"].value_counts().items()}
    print(f"Agreement with {exp}: r={r:.4f}, mean |diff|={res['mean_abs_diff']:.5f}")
    save_json(res, os.path.join(cfg["out_dir"], "origa_cdr_agreement.json"))
    return res


# ---------------- HYGD heuristic (cdr_baseline.py) ----------------
def mask_border_with_fov(image, shrink_ratio):
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    radius = int(min(h, w) / 2 * shrink_ratio)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)
    result = image.copy()
    result[mask == 0] = 0
    return result, mask


def largest_component_bbox(binary_mask, min_area):
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if n_labels <= 1:
        return None
    # skip label 0 (background)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.max() < min_area:
        return None
    best_label = 1 + int(np.argmax(areas))
    x, y, w, h, area = stats[best_label]
    return x, y, w, h, area, (labels == best_label)


def estimate_cdr(image_rgb, shrink_ratio, disc_pct, cup_pct, min_area):
    masked, fov_mask = mask_border_with_fov(image_rgb, shrink_ratio)
    gray = cv2.cvtColor(masked, cv2.COLOR_RGB2GRAY)

    fov_pixels = gray[fov_mask > 0]
    if fov_pixels.size == 0:
        return None

    disc_thresh = np.percentile(fov_pixels, disc_pct)
    disc_binary = ((gray >= disc_thresh) & (fov_mask > 0)).astype(np.uint8) * 255
    disc_binary = cv2.morphologyEx(disc_binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    disc_result = largest_component_bbox(disc_binary, min_area)
    if disc_result is None:
        return None
    dx, dy, dw, dh, d_area, disc_mask = disc_result

    # cup: brighter sub-threshold, searched only within the disc bounding box
    disc_region_gray = gray[dy:dy + dh, dx:dx + dw]
    if disc_region_gray.size == 0:
        return None
    cup_thresh = np.percentile(disc_region_gray, cup_pct)
    cup_binary_local = (disc_region_gray >= cup_thresh).astype(np.uint8) * 255
    cup_binary_local = cv2.morphologyEx(cup_binary_local, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    cup_result = largest_component_bbox(cup_binary_local, max(min_area // 4, 10))
    if cup_result is None:
        return None
    _, _, _, cup_h, _, _ = cup_result

    if dh <= 0:
        return None
    vertical_cdr = cup_h / dh
    return float(np.clip(vertical_cdr, 0.0, 1.0))


def compute_cdr_for_all(df, images_dir, cfg):
    results = []
    n_failed = 0
    for _, row in df.iterrows():
        img_path = os.path.join(images_dir, row["Image Name"])
        image = cv2.imread(img_path)
        if image is None:
            n_failed += 1
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        cdr = estimate_cdr(image, cfg["border_shrink_ratio"], cfg["disc_percentile"],
                            cfg["cup_percentile"], cfg["min_region_area"])
        if cdr is None:
            n_failed += 1
            cdr = float("nan")
        results.append({
            "image_name": row["Image Name"], "patient": int(row["Patient"]),
            "label": 1 if row["Label"] == "GON+" else 0, "split": row["split"],
            "fold": row["fold"], "cdr": cdr,
        })
    print(f"CDR estimation: {n_failed}/{len(df)} images failed detection "
          f"({n_failed/len(df)*100:.1f}%) -- excluded from evaluation")
    return pd.DataFrame(results)


def find_best_cdr_threshold(dev_df):
    """Grid search over CDR thresholds on the dev set, maximizing MCC
    (a single balanced metric, avoiding the class-imbalance trap accuracy
    has)."""
    valid = dev_df.dropna(subset=["cdr"])
    thresholds = np.linspace(valid["cdr"].min(), valid["cdr"].max(), 200)
    best_t, best_mcc = 0.5, -1.0
    for t in thresholds:
        pred = (valid["cdr"] >= t).astype(int)
        mcc = matthews_corrcoef(valid["label"], pred)
        if mcc > best_mcc:
            best_mcc, best_t = mcc, t
    return float(best_t), float(best_mcc)


def bootstrap_ci(y_true, y_score, threshold, n_bootstrap=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    n = len(y_true)
    aucs, accs = [], []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        yt, ys = y_true[idx], y_score[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, ys))
        accs.append(accuracy_score(yt, (ys >= threshold).astype(int)))
    return {
        "auc_ci": tuple(np.percentile(aucs, [2.5, 97.5])) if aucs else (float("nan"), float("nan")),
        "accuracy_ci": tuple(np.percentile(accs, [2.5, 97.5])) if accs else (float("nan"), float("nan")),
    }


def report_hygd(y_true, y_score, threshold, label, out_dir):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)

    auc = roc_auc_score(y_true, y_score)
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    sens_lo, sens_hi = wilson_ci(int(tp), int(tp + fn))
    spec_lo, spec_hi = wilson_ci(int(tn), int(tn + fp))
    boot = bootstrap_ci(y_true, y_score, threshold)
    report_str = classification_report(y_true, y_pred, target_names=["GON-", "GON+"], digits=4, zero_division=0)

    print(f"\n=== {label} (threshold={threshold:.4f}, N={len(y_true)}) ===")
    print(f"AUC:         {auc:.4f}  (95% CI: {boot['auc_ci'][0]:.4f}-{boot['auc_ci'][1]:.4f})")
    print(f"Accuracy:    {acc:.4f}  (95% CI: {boot['accuracy_ci'][0]:.4f}-{boot['accuracy_ci'][1]:.4f})")
    print(f"Sensitivity: {sens:.4f}  (Wilson 95% CI: {sens_lo:.4f}-{sens_hi:.4f})")
    print(f"Specificity: {spec:.4f}  (Wilson 95% CI: {spec_lo:.4f}-{spec_hi:.4f})")
    print(f"MCC:         {mcc:.4f}")
    print(report_str)

    safe = label.lower().replace(" ", "_")
    with open(os.path.join(out_dir, f"cdr_report_{safe}.txt"), "w") as f:
        f.write(f"{label} (threshold={threshold:.4f})\n\n{report_str}")

    return {"auc": float(auc), "accuracy": float(acc), "mcc": float(mcc),
            "sensitivity": float(sens), "specificity": float(spec),
            "sensitivity_wilson_ci": (float(sens_lo), float(sens_hi)),
            "specificity_wilson_ci": (float(spec_lo), float(spec_hi)),
            "auc_ci": boot["auc_ci"], "accuracy_ci": boot["accuracy_ci"]}


def hygd_main(cfg):
    df = pd.read_csv(cfg["labels_with_splits_csv"])

    print("Computing heuristic CDR for all images (deterministic, no training)...")
    cdr_df = compute_cdr_for_all(df, cfg["images_dir"], cfg)
    cdr_df.to_csv(os.path.join(cfg["out_dir"], "hygd_cdr_values.csv"), index=False)

    dev_image = cdr_df[cdr_df["split"] == "dev"].dropna(subset=["cdr"])
    test_image = cdr_df[cdr_df["split"] == "test"].dropna(subset=["cdr"])

    # threshold chosen on dev set only (mirrors DL pipeline's OOF calibration discipline)
    threshold, dev_mcc = find_best_cdr_threshold(dev_image)
    print(f"\nBest CDR threshold (chosen on dev set, max MCC): {threshold:.4f} (dev MCC={dev_mcc:.4f})")

    dev_patient = dev_image.groupby("patient", as_index=False).agg(label=("label", "first"), cdr=("cdr", "mean"))
    test_patient = test_image.groupby("patient", as_index=False).agg(label=("label", "first"), cdr=("cdr", "mean"))

    results = {}
    results["dev_image"] = report_hygd(dev_image["label"], dev_image["cdr"], threshold, "CDR Dev image-level", cfg["out_dir"])
    results["dev_patient"] = report_hygd(dev_patient["label"], dev_patient["cdr"], threshold, "CDR Dev patient-level", cfg["out_dir"])
    results["test_image"] = report_hygd(test_image["label"], test_image["cdr"], threshold, "CDR Test image-level", cfg["out_dir"])
    results["test_patient"] = report_hygd(test_patient["label"], test_patient["cdr"], threshold, "CDR Test patient-level", cfg["out_dir"])
    results["threshold"] = threshold
    results["detection_failure_rate"] = float(cdr_df["cdr"].isna().mean())

    save_json(results, os.path.join(cfg["out_dir"], "hygd_cdr_heuristic_results.json"))

    print(f"\nDone. Saved -> {os.path.join(cfg['out_dir'], 'hygd_cdr_heuristic_results.json')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hygd", action="store_true", help="also run the HYGD heuristic CDR baseline")
    args = ap.parse_args()
    out_dir = os.path.join(config.RESULTS_DIR, "cdr")
    os.makedirs(out_dir, exist_ok=True)

    origa_cfg = {"masks_dir": config.ORIGA_MASKS_DIR, "labels_csv": config.ORIGA_LABELS_CSV, "out_dir": out_dir}
    origa_main(origa_cfg)
    origa_agreement(origa_cfg)

    if args.hygd:
        hygd_cfg = {"labels_with_splits_csv": os.path.join(config.run_dir(config.REFERENCE_SEED), "labels_with_splits.csv"),
                    "images_dir": config.HYGD_IMAGES_DIR, "out_dir": out_dir,
                    "border_shrink_ratio": config.TRAIN["border_shrink_ratio"],
                    "disc_percentile": 98.0, "cup_percentile": 99.7, "min_region_area": 50}
        hygd_main(hygd_cfg)


if __name__ == "__main__":
    main()
