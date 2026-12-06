"""
08_supplementary_stats.py -- statistics computed from saved predictions (no GPU).

  A  Patient-clustered bootstrap CIs for the seed-42 test set      (Section 4.1)
  B  Calibration: Brier score, ECE, reliability-diagram points     (Table 9, Fig. 3)
  D  PAPILA per-patient result (patient GON+ if either eye is)     (Table 5, second row)

Code from final_checks.py (parts A, B, D).
Needs: 02_evaluate_internal.py (seed 42) and 05_external_zero_shot.py.

Usage:
    python scripts/08_supplementary_stats.py
Output: results/supplementary_stats.json
"""
import os
import sys
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.stats import binary_metrics, cluster_bootstrap, brier_ece, wilson_ci, save_json


def main():
    ev = config.EVAL
    nb, seed = ev["n_bootstrap"], ev["bootstrap_seed"]
    idir = os.path.join(config.RESULTS_DIR, "internal", f"seed{config.REFERENCE_SEED}")
    xdir = os.path.join(config.RESULTS_DIR, "external")
    with open(os.path.join(idir, "metrics.json")) as f:
        m = json.load(f)
    thr_img, thr_pat = m["calibrated_image_threshold"], m["calibrated_patient_threshold"]
    img = pd.read_csv(os.path.join(idir, "test_predictions_image_level.csv"))
    pat = pd.read_csv(os.path.join(idir, "test_predictions_patient_level.csv"))
    out = {}

    # A -- patient-clustered bootstrap
    out["clustered_ci"] = {}
    for name, df, thr in [("image_level", img, thr_img), ("patient_level", pat, thr_pat)]:
        out["clustered_ci"][name] = {"point": binary_metrics(df["label"], df["prob"], thr),
                                     "ci": cluster_bootstrap(df, thr, nb, seed)}
        print(f"[A] {name}: " + ", ".join(f"{k} {v[0]:.3f}-{v[1]:.3f}" for k, v in out["clustered_ci"][name]["ci"].items()))

    # B -- calibration
    out["calibration"] = {}
    sets = [("hygd_test_image", os.path.join(idir, "test_predictions_image_level.csv")),
            ("hygd_test_patient", os.path.join(idir, "test_predictions_patient_level.csv")),
            ("papila_per_eye", os.path.join(xdir, "papila_predictions.csv")),
            ("origa", os.path.join(xdir, "origa_predictions.csv"))]
    for name, path in sets:
        if not os.path.exists(path):
            print(f"[B] {name}: {path} missing -- skipped")
            continue
        d = pd.read_csv(path)
        brier, ece, bins = brier_ece(d["label"], d["prob"], ev["ece_bins"])
        prev = float(d["label"].mean())
        out["calibration"][name] = {"n": int(len(d)), "brier": brier, "ece": ece, "prevalence": prev,
                                    "brier_prevalence_only": prev * (1 - prev), "reliability_bins": bins}
        print(f"[B] {name:18s} N={len(d):4d} Brier={brier:.3f} ECE={ece:.3f} (prevalence-only Brier {prev*(1-prev):.3f})")

    # D -- PAPILA per patient (any-eye-positive label, mean probability)
    pp = os.path.join(xdir, "papila_predictions.csv")
    if os.path.exists(pp):
        p = pd.read_csv(pp)
        q = p.groupby("patient").agg(label=("label", "max"), prob=("prob", "mean")).reset_index()
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(nb):
            s = q.iloc[rng.choice(len(q), len(q), replace=True)]
            if s["label"].nunique() == 2:
                boots.append(roc_auc_score(s["label"], s["prob"]))
        mm = binary_metrics(q["label"], q["prob"], thr_img)
        out["papila_per_patient"] = {**mm, "n_patients": int(len(q)), "n_positive": int(q["label"].sum()),
                                     "auc_ci": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
                                     "sens_wilson": wilson_ci(mm["tp"], mm["tp"] + mm["fn"]),
                                     "spec_wilson": wilson_ci(mm["tn"], mm["tn"] + mm["fp"])}
        print(f"[D] PAPILA per patient: AUC {mm['auc']:.3f} {out['papila_per_patient']['auc_ci']}, "
              f"sens {mm['sensitivity']:.3f}, spec {mm['specificity']:.3f}, MCC {mm['mcc']:.3f}")

    save_json(out, os.path.join(config.RESULTS_DIR, "supplementary_stats.json"))
    print(f"\nSaved -> {os.path.join(config.RESULTS_DIR, 'supplementary_stats.json')}")


if __name__ == "__main__":
    main()
