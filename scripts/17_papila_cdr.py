"""
17_papila_cdr.py -- expert-contour cup-to-disc ratio (CDR) baseline on PAPILA (revision, M4).

PAPILA provides optic disc and cup contours drawn by two experts for every eye
(ExpertsSegmentations/Contours/RETxxxOD_{disc,cup}_exp{1,2}.txt, x/y points in pixels).
Vertical CDR = vertical extent of the cup contour / vertical extent of the disc contour,
per expert and averaged over the two experts.

  A  Inter-expert agreement (Pearson r, mean absolute difference).
  B  AUC on all 488 eyes (patient-clustered bootstrap CI) and per patient; paired
     comparison with the zero-shot ensemble (patient-clustered bootstrap of the AUC
     difference, and DeLong for reference).
  C  The fixed few-shot evaluation set of step 07 (98 patients, 196 eyes): CDR AUC,
     plus sensitivity/specificity at thresholds chosen on the remaining PAPILA
     patients (95% sensitivity and Youden's J), for direct comparison with Table 7.

The expert CDR uses manual segmentation, so it is an oracle reference for a geometric
feature, not a deployable competitor.

Setup: extract ExpertsSegmentations.rar into the PAPILA folder, giving
    <PAPILA_ROOT>/ExpertsSegmentations/Contours/
or set PAPILA_CONTOURS_DIR in config.py.
Needs: 05_external_zero_shot.py (results/external/papila_predictions.csv).
Usage:
    python scripts/17_papila_cdr.py
Outputs: results/revision/papila_cdr/{papila_cdr_values.csv, papila_cdr.json}
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.stats import (binary_metrics, cluster_bootstrap, delong_test, cluster_bootstrap_auc_diff,
                        threshold_youden, save_json)

CONTOURS = getattr(config, "PAPILA_CONTOURS_DIR",
                   os.path.join(config.PAPILA_ROOT, "ExpertsSegmentations", "Contours"))


def find_threshold_for_sensitivity(y, p, target):
    """Highest threshold with sensitivity >= target (same rule as hygd.common, without torch)."""
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    for t in np.unique(p)[::-1]:
        if ((p >= t) & (y == 1)).sum() / max((y == 1).sum(), 1) >= target:
            return float(t)
    return float(p.min())


def vertical_extent(path):
    pts = np.loadtxt(path)
    return float(pts[:, 1].max() - pts[:, 1].min())


def auc_ci(df, col, nb, seed):
    d = pd.DataFrame({"patient": df["patient"].values, "label": df["label"].values, "prob": df[col].values})
    return cluster_bootstrap(d, 0.5, nb, seed)["auc"]


def main():
    ev = config.EVAL
    nb, bs = ev["n_bootstrap"], ev["bootstrap_seed"]
    out_dir = os.path.join(config.RESULTS_DIR, "revision", "papila_cdr")
    os.makedirs(out_dir, exist_ok=True)
    assert os.path.isdir(CONTOURS), f"contour folder not found: {CONTOURS}"
    df = pd.read_csv(os.path.join(config.RESULTS_DIR, "external", "papila_predictions.csv"))
    for e in ("exp1", "exp2"):
        vals = []
        for n in df["image_name"]:
            stem = os.path.splitext(n)[0]
            vals.append(vertical_extent(os.path.join(CONTOURS, f"{stem}_cup_{e}.txt"))
                        / vertical_extent(os.path.join(CONTOURS, f"{stem}_disc_{e}.txt")))
        df[f"cdr_{e}"] = vals
    df["cdr"] = (df["cdr_exp1"] + df["cdr_exp2"]) / 2
    df.to_csv(os.path.join(out_dir, "papila_cdr_values.csv"), index=False)
    out = {"n_eyes": int(len(df)), "n_patients": int(df["patient"].nunique()), "contours_dir": CONTOURS}

    # A
    out["inter_expert"] = {"pearson_r": float(np.corrcoef(df["cdr_exp1"], df["cdr_exp2"])[0, 1]),
                           "mean_abs_diff": float((df["cdr_exp1"] - df["cdr_exp2"]).abs().mean()),
                           "cdr_mean": float(df["cdr"].mean()), "cdr_sd": float(df["cdr"].std(ddof=1))}
    print(f"Inter-expert CDR: r = {out['inter_expert']['pearson_r']:.3f}, "
          f"mean |diff| = {out['inter_expert']['mean_abs_diff']:.3f}")

    # B all eyes
    y = df["label"].values
    out["all_eyes"] = {c: {"auc": float(roc_auc_score(y, df[c])), "auc_cluster_ci": auc_ci(df, c, nb, bs)}
                       for c in ["cdr", "cdr_exp1", "cdr_exp2", "prob"]}
    a_cdr, a_ens, p_dl = delong_test(y, df["cdr"], df["prob"])
    ci_diff, p_cl = cluster_bootstrap_auc_diff(df, "cdr", "prob", nb, bs)
    out["all_eyes"]["cdr_vs_ensemble"] = {"delta_auc": a_cdr - a_ens, "cluster_bootstrap_ci": ci_diff,
                                          "cluster_bootstrap_p": p_cl, "delong_p_eyes_independent": p_dl}
    pp = df.groupby("patient", as_index=False).agg(label=("label", "max"), cdr=("cdr", "max"), prob=("prob", "mean"))
    out["per_patient"] = {"n": int(len(pp)), "auc_cdr_max_eye": float(roc_auc_score(pp["label"], pp["cdr"])),
                          "auc_ensemble": float(roc_auc_score(pp["label"], pp["prob"]))}
    for c in ["cdr", "cdr_exp1", "cdr_exp2", "prob"]:
        r = out["all_eyes"][c]
        print(f"  all eyes AUC {c:9s} {r['auc']:.3f} ({r['auc_cluster_ci'][0]:.3f}-{r['auc_cluster_ci'][1]:.3f})")
    print(f"  CDR - ensemble: {a_cdr - a_ens:+.3f} (clustered 95% CI {ci_diff[0]:+.3f} to {ci_diff[1]:+.3f}, p={p_cl:.4f})")
    print(f"  per patient: CDR {out['per_patient']['auc_cdr_max_eye']:.3f}, ensemble {out['per_patient']['auc_ensemble']:.3f}")

    # C fixed evaluation set of step 07
    cfg = config.ADAPTATION
    pat = df.groupby("patient")["label"].max().reset_index()
    pool, evp = train_test_split(pat, test_size=cfg["eval_fraction"], stratify=pat["label"], random_state=cfg["seed"])
    E = df[df["patient"].isin(evp["patient"])]
    P = df[df["patient"].isin(pool["patient"])]
    thr95 = find_threshold_for_sensitivity(P["label"], P["cdr"], 0.95)
    thr_j = threshold_youden(P["label"], P["cdr"])
    out["fixed_eval_set"] = {
        "n_patients": int(len(evp)), "n_eyes": int(len(E)), "n_gon_pos_eyes": int(E["label"].sum()),
        "auc_cdr": float(roc_auc_score(E["label"], E["cdr"])), "auc_cdr_cluster_ci": auc_ci(E, "cdr", nb, bs),
        "auc_ensemble_zero_shot": float(roc_auc_score(E["label"], E["prob"])),
        "threshold_sens95_from_pool": thr95, "at_sens95_threshold": binary_metrics(E["label"], E["cdr"], thr95),
        "threshold_youden_from_pool": thr_j, "at_youden_threshold": binary_metrics(E["label"], E["cdr"], thr_j),
    }
    f = out["fixed_eval_set"]
    print(f"\nFixed evaluation set ({f['n_patients']} patients, {f['n_eyes']} eyes): CDR AUC {f['auc_cdr']:.3f} "
          f"({f['auc_cdr_cluster_ci'][0]:.3f}-{f['auc_cdr_cluster_ci'][1]:.3f}); ensemble zero-shot {f['auc_ensemble_zero_shot']:.3f}")
    for k in ["at_sens95_threshold", "at_youden_threshold"]:
        mm = f[k]
        print(f"  {k:20s} thr {mm['threshold']:.3f}: sens {mm['sensitivity']:.3f} spec {mm['specificity']:.3f} "
              f"bal.acc {mm['balanced_accuracy']:.3f}")
    save_json(out, os.path.join(out_dir, "papila_cdr.json"))
    print(f"Saved -> {out_dir}")


if __name__ == "__main__":
    main()
