"""
15_calibration_extra.py -- additional calibration and uncertainty statistics (revision, M7).
No GPU; works from saved predictions.

  A  Calibration intercept (calibration-in-the-large) and slope (logistic recalibration
     of y on logit(p)) for the HYGD test set (image and patient level), PAPILA and ORIGA.
  B  Equal-mass (adaptive) ECE with 10 bins, next to the equal-width ECE, and bin counts.
  C  Post-hoc recalibration (temperature scaling and Platt scaling) fitted on the
     development out-of-fold predictions (image level; patient level separately) and
     applied unchanged to the test set, PAPILA and ORIGA: Brier, ECE, intercept and
     slope before and after. Both are monotone, so AUC is unchanged.
  D  PAPILA per eye: patient-clustered bootstrap CIs (fellow eyes are correlated);
     PAPILA per patient: Wilson/bootstrap CI for accuracy.
  E  Range (min-max) across seeds for Table 2.

Needs: steps 02 (all seeds), 03, 05.
Usage:
    python scripts/15_calibration_extra.py
Output: results/revision/calibration_extra.json
"""
import os
import sys
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, minimize
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.stats import binary_metrics, cluster_bootstrap, brier_ece, wilson_ci, save_json

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def nll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def calibration_intercept_slope(y, p):
    """Slope: logistic regression y ~ a + b*logit(p).
    Intercept (calibration-in-the-large): y ~ a + offset(logit(p))."""
    y = np.asarray(y, float); z = logit(p)
    slope_fit = minimize(lambda w: nll(y, sigmoid(w[0] + w[1] * z)), x0=[0.0, 1.0], method="BFGS")
    int_fit = minimize_scalar(lambda a: nll(y, sigmoid(a + z)), bounds=(-10, 10), method="bounded")
    return {"calibration_intercept": float(int_fit.x), "calibration_slope": float(slope_fit.x[1])}


def adaptive_ece(y, p, n_bins=10):
    y = np.asarray(y, float); p = np.asarray(p, float)
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    ece, pts = 0.0, []
    for b in bins:
        if len(b) == 0:
            continue
        conf, frac = p[b].mean(), y[b].mean()
        ece += len(b) / len(p) * abs(frac - conf)
        pts.append((float(conf), float(frac), int(len(b))))
    return float(ece), pts


def calib_block(y, p, n_bins):
    brier, ece, bins = brier_ece(y, p, n_bins)
    aece, abins = adaptive_ece(y, p, n_bins)
    prev = float(np.mean(y))
    return {"n": int(len(y)), "brier": brier, "brier_prevalence_only": prev * (1 - prev),
            "ece_equal_width": ece, "ece_equal_mass": aece,
            "reliability_equal_width": bins, "reliability_equal_mass": abins,
            "prob_min": float(np.min(p)), "prob_max": float(np.max(p)),
            **calibration_intercept_slope(y, p)}


def fit_temperature(y, p):
    z = logit(p); y = np.asarray(y, float)
    r = minimize_scalar(lambda t: nll(y, sigmoid(z / t)), bounds=(0.05, 20), method="bounded")
    return float(r.x)


def fit_platt(y, p):
    """Logistic recalibration a + b*logit(p) (Platt scaling); unlike temperature scaling
    it can also shift probabilities, which matters when they are centred away from 0.5."""
    z = logit(p); y = np.asarray(y, float)
    r = minimize(lambda w: nll(y, sigmoid(w[0] + w[1] * z)), x0=[0.0, 1.0], method="BFGS")
    return float(r.x[0]), float(r.x[1])


def main():
    ev = config.EVAL
    nb, bs, nbins = ev["n_bootstrap"], ev["bootstrap_seed"], ev["ece_bins"]
    idir = os.path.join(config.RESULTS_DIR, "internal", f"seed{config.REFERENCE_SEED}")
    xdir = os.path.join(config.RESULTS_DIR, "external")
    with open(os.path.join(idir, "metrics.json")) as f:
        m = json.load(f)
    thr_img = m["calibrated_image_threshold"]
    sets = {
        "hygd_test_image": pd.read_csv(os.path.join(idir, "test_predictions_image_level.csv")),
        "hygd_test_patient": pd.read_csv(os.path.join(idir, "test_predictions_patient_level.csv")),
        "papila_per_eye": pd.read_csv(os.path.join(xdir, "papila_predictions.csv")),
        "origa": pd.read_csv(os.path.join(xdir, "origa_predictions.csv")),
    }
    oof_img = pd.read_csv(os.path.join(idir, "oof_predictions_image_level.csv"))
    oof_pat = pd.read_csv(os.path.join(idir, "oof_predictions_patient_level.csv"))
    out = {}

    # A + B
    out["calibration"] = {k: calib_block(d["label"].values, d["prob"].values, nbins) for k, d in sets.items()}
    out["calibration"]["hygd_dev_oof_image"] = calib_block(oof_img["label"].values, oof_img["prob"].values, nbins)
    print("Calibration (intercept, slope, ECE equal-width / equal-mass):")
    for k, c in out["calibration"].items():
        print(f"  {k:20s} int {c['calibration_intercept']:+.3f} slope {c['calibration_slope']:.3f} "
              f"ECE {c['ece_equal_width']:.3f} / {c['ece_equal_mass']:.3f}  Brier {c['brier']:.3f}")

    # C post-hoc recalibration fitted on development OOF only (temperature and Platt)
    t_img = fit_temperature(oof_img["label"], oof_img["prob"])
    t_pat = fit_temperature(oof_pat["label"], oof_pat["prob"])
    pl_img = fit_platt(oof_img["label"], oof_img["prob"])
    pl_pat = fit_platt(oof_pat["label"], oof_pat["prob"])
    out["recalibration"] = {"fitted_on": "development OOF predictions",
                            "temperature": {"image": t_img, "patient": t_pat},
                            "platt": {"image": pl_img, "patient": pl_pat}}
    print(f"\nRecalibration fitted on OOF: temperature image {t_img:.3f} / patient {t_pat:.3f}; "
          f"Platt image a={pl_img[0]:.3f} b={pl_img[1]:.3f}")
    keys = ["brier", "ece_equal_width", "ece_equal_mass", "calibration_intercept", "calibration_slope"]
    for k, d in sets.items():
        lvl = "patient" if k == "hygd_test_patient" else "image"
        z = logit(d["prob"].values)
        variants = {"temperature": sigmoid(z / out["recalibration"]["temperature"][lvl]),
                    "platt": sigmoid(out["recalibration"]["platt"][lvl][0] + out["recalibration"]["platt"][lvl][1] * z)}
        entry = {"before": {x: out["calibration"][k][x] for x in keys}}
        for v, pv in variants.items():
            c = calib_block(d["label"].values, pv, nbins)
            entry[v] = {x: c[x] for x in keys + ["reliability_equal_width"]}
        out["recalibration"][k] = entry
        b, t, pl = entry["before"], entry["temperature"], entry["platt"]
        print(f"  {k:20s} Brier {b['brier']:.3f} -> T {t['brier']:.3f} / Platt {pl['brier']:.3f};  "
              f"ECE {b['ece_equal_width']:.3f} -> T {t['ece_equal_width']:.3f} / Platt {pl['ece_equal_width']:.3f}")

    # D PAPILA clustered intervals
    pap = sets["papila_per_eye"]
    m_eye = binary_metrics(pap["label"], pap["prob"], thr_img)
    out["papila_per_eye_clustered"] = {"point": m_eye, "cluster_bootstrap_ci": cluster_bootstrap(pap, thr_img, nb, bs)}
    pp = pap.groupby("patient", as_index=False).agg(label=("label", "max"), prob=("prob", "mean"))
    m_pat = binary_metrics(pp["label"], pp["prob"], thr_img)
    acc_k = int(m_pat["tp"] + m_pat["tn"])
    rng = np.random.default_rng(bs)
    boots = []
    for _ in range(nb):
        s = pp.iloc[rng.integers(0, len(pp), len(pp))]
        boots.append(((s["prob"] >= thr_img).astype(int) == s["label"]).mean())
    out["papila_per_patient_accuracy"] = {"accuracy": m_pat["accuracy"], "n": int(len(pp)),
                                          "wilson_ci": wilson_ci(acc_k, len(pp)),
                                          "bootstrap_ci": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))}
    ci = out["papila_per_eye_clustered"]["cluster_bootstrap_ci"]
    print(f"\nPAPILA per eye, patient-clustered CI: AUC {ci['auc'][0]:.3f}-{ci['auc'][1]:.3f}, "
          f"accuracy {ci['accuracy'][0]:.3f}-{ci['accuracy'][1]:.3f}, sens {ci['sensitivity'][0]:.3f}-{ci['sensitivity'][1]:.3f}, "
          f"spec {ci['specificity'][0]:.3f}-{ci['specificity'][1]:.3f}")
    a = out["papila_per_patient_accuracy"]
    print(f"PAPILA per patient accuracy {a['accuracy']:.3f} (Wilson {a['wilson_ci'][0]:.3f}-{a['wilson_ci'][1]:.3f})")

    # E seed ranges
    t2 = os.path.join(config.RESULTS_DIR, "table2_multiseed.json")
    if os.path.exists(t2):
        with open(t2) as f:
            tab = json.load(f)
        out["seed_ranges"] = {k: {"min": float(min(v["values"])), "max": float(max(v["values"])),
                                  "mean": v["mean"], "sd": v["sd"]} for k, v in tab["metrics"].items()}
        print("\nSeed ranges:", {k: (round(v["min"], 3), round(v["max"], 3)) for k, v in out["seed_ranges"].items()})

    save_json(out, os.path.join(config.RESULTS_DIR, "revision", "calibration_extra.json"))
    print(f"\nSaved -> {os.path.join(config.RESULTS_DIR, 'revision', 'calibration_extra.json')}")


if __name__ == "__main__":
    main()
