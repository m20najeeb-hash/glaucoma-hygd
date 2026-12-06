"""
16_shortcut_analysis.py -- how much of the HYGD label is predictable from acquisition
properties alone, and does the ensemble discriminate beyond them? (revision, M5)

Every image is resized to 384 px before the network sees it, so the raw width is not
an input; width is treated as a proxy for acquisition session/settings.

  A  Acquisition features per image: width, file size, FundusQ-Net quality score,
     mean R/G/B inside the fundus, green-channel SD, sharpness (variance of the
     Laplacian) and field-of-view fill fraction.
  B  Single-feature AUCs, and patient-grouped 5-fold cross-validated AUC of a logistic
     regression on (i) all features, (ii) all except width, (iii) width only,
     repeated over 5 random fold assignments.
  C  Seed-42 test set: acquisition-only model trained on the development images,
     applied to the test images, compared with the ensemble (DeLong).
  D  Seed-42 test set: "within-stratum" AUC of the ensemble, counting only GON+/GON-
     pairs in the same width bucket x quality tertile, with a permutation p-value
     (labels permuted within strata); permutation test of the AUC inside the
     1850-1899 px bucket.
  E  Seed 2024 re-evaluated without the test patient who contributes the most images.

Needs: Labels.csv + HYGD images; steps 02 (seeds 42 and 2024).
Usage:
    python scripts/16_shortcut_analysis.py
Outputs: results/revision/shortcut/{acquisition_features.csv, shortcut.json}
"""
import os
import sys
import json

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.stats import binary_metrics, delong_test, save_json

FEATURES = ["width", "file_kb", "quality", "mean_r", "mean_g", "mean_b", "sd_g", "sharpness", "fov_fill"]
N_PERM = 2000


def image_features(path):
    img = cv2.imread(path)
    h, w = img.shape[:2]
    small = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    fg = grey > 10
    b, g, r = [small[..., c][fg] for c in range(3)]
    return {"width": w, "height": h, "file_kb": os.path.getsize(path) / 1024,
            "mean_r": float(r.mean()), "mean_g": float(g.mean()), "mean_b": float(b.mean()),
            "sd_g": float(g.std()), "sharpness": float(cv2.Laplacian(grey, cv2.CV_64F)[fg].var()),
            "fov_fill": float(fg.mean())}


def grouped_cv_auc(X, y, groups, n_repeats=5):
    aucs = []
    for rep in range(n_repeats):
        oof = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=rep).split(X, y, groups):
            mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            mdl.fit(X[tr], y[tr])
            oof[te] = mdl.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs)), float(np.std(aucs, ddof=1))


def within_stratum_auc(y, p, strata):
    num = den = 0.0
    for s in np.unique(strata):
        m = strata == s
        pos, neg = p[m & (y == 1)], p[m & (y == 0)]
        if len(pos) == 0 or len(neg) == 0:
            continue
        diff = pos[:, None] - neg[None, :]
        num += (diff > 0).sum() + 0.5 * (diff == 0).sum()
        den += diff.size
    return (num / den if den else float("nan")), int(den)


def main():
    out_dir = os.path.join(config.RESULTS_DIR, "revision", "shortcut")
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(config.HYGD_LABELS_CSV)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    print(f"Computing acquisition features for {len(df)} images ...")
    feats = []
    for i, n in enumerate(df["Image Name"]):
        feats.append(image_features(os.path.join(config.HYGD_IMAGES_DIR, n)))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(df)}")
    F = pd.concat([df[["Image Name", "Patient", "Label", "Quality Score"]].reset_index(drop=True),
                   pd.DataFrame(feats)], axis=1).rename(columns={"Quality Score": "quality"})
    F["y"] = (F["Label"] == "GON+").astype(int)
    F["width_bucket"] = (F["width"] // 50 * 50).clip(upper=1950)
    F["quality_tertile"] = pd.qcut(F["quality"], 3, labels=False)
    F.to_csv(os.path.join(out_dir, "acquisition_features.csv"), index=False)
    y, groups = F["y"].values, F["Patient"].values
    out = {"n_images": int(len(F)), "features": FEATURES}

    # B
    out["single_feature_auc"] = {f: float(roc_auc_score(y, F[f])) for f in FEATURES}
    print("\nSingle-feature AUC (0.5 = no information; <0.5 = inverse association):")
    for f, a in out["single_feature_auc"].items():
        print(f"  {f:10s} {a:.3f}")
    out["grouped_cv_auc"] = {}
    for name, cols in [("all_features", FEATURES), ("all_except_width", [c for c in FEATURES if c != "width"]),
                       ("width_only", ["width"]), ("quality_only", ["quality"])]:
        mu, sd = grouped_cv_auc(F[cols].values.astype(float), y, groups)
        out["grouped_cv_auc"][name] = {"mean": mu, "sd": sd, "features": cols}
        print(f"  patient-grouped CV AUC, {name:18s} {mu:.3f} ± {sd:.3f}")

    # C + D on seed 42
    rd = config.RUNS[config.REFERENCE_SEED]
    s = pd.read_csv(os.path.join(rd, "labels_with_splits.csv"))
    idir = os.path.join(config.RESULTS_DIR, "internal", f"seed{config.REFERENCE_SEED}")
    test = pd.read_csv(os.path.join(idir, "test_predictions_image_level.csv"))
    with open(os.path.join(idir, "metrics.json")) as f:
        thr = json.load(f)["calibrated_image_threshold"]
    Fi = F.set_index("Image Name")
    dev_names = s.loc[s["split"] == "dev", "Image Name"]
    mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    mdl.fit(Fi.loc[dev_names, FEATURES].values.astype(float), Fi.loc[dev_names, "y"].values)
    T = test.join(Fi[FEATURES + ["width_bucket", "quality_tertile"]], on="image_name")
    T["acq_prob"] = mdl.predict_proba(T[FEATURES].values.astype(float))[:, 1]
    a_acq, a_ens, p_dl = delong_test(T["label"], T["acq_prob"], T["prob"])
    out["test_acquisition_model"] = {"auc_acquisition_only": a_acq, "auc_ensemble": a_ens, "delong_p": p_dl,
                                     "n_test_images": int(len(T))}
    print(f"\nSeed-42 test: acquisition-only model AUC {a_acq:.3f} vs ensemble {a_ens:.3f} (DeLong p={p_dl:.4f})")
    # incremental value: likelihood-ratio tests between nested logistic models on the test set
    yt_ = T["label"].values.astype(float)
    def _logit(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    def _ll(cols):
        X = np.column_stack([np.ones(len(yt_))] + cols)
        f = lambda w: -np.sum(yt_ * (X @ w) - np.logaddexp(0, X @ w))
        return -minimize(f, np.zeros(X.shape[1]), method="BFGS").fun
    za, ze = _logit(T["acq_prob"]), _logit(T["prob"])
    l_a, l_e, l_b = _ll([za]), _ll([ze]), _ll([za, ze])
    rho = float(spearmanr(T["acq_prob"], T["prob"]).correlation)
    out["test_acquisition_model"].update({
        "spearman_acq_vs_ensemble": rho,
        "lr_chi2_ensemble_added_to_acq": 2 * (l_b - l_a), "lr_p_ensemble_added_to_acq": float(chi2.sf(2 * (l_b - l_a), 1)),
        "lr_chi2_acq_added_to_ensemble": 2 * (l_b - l_e), "lr_p_acq_added_to_ensemble": float(chi2.sf(2 * (l_b - l_e), 1))})
    print(f"  Spearman rho {rho:.2f}; LR chi2 ensemble|acq {2 * (l_b - l_a):.1f}, acq|ensemble {2 * (l_b - l_e):.1f}")

    yt, pt = T["label"].values, T["prob"].values
    strata = (T["width_bucket"].astype(int).astype(str) + "_" + T["quality_tertile"].astype(int).astype(str)).values
    auc_ws, npairs = within_stratum_auc(yt, pt, strata)
    rng = np.random.default_rng(config.EVAL["bootstrap_seed"])
    perm = []
    for _ in range(N_PERM):
        yp = yt.copy()
        for st in np.unique(strata):
            m = np.where(strata == st)[0]
            yp[m] = rng.permutation(yp[m])
        perm.append(within_stratum_auc(yp, pt, strata)[0])
    p_perm = float((np.sum(np.array(perm) >= auc_ws) + 1) / (N_PERM + 1))
    out["within_stratum_auc"] = {"strata": "width bucket x quality tertile", "auc": auc_ws,
                                 "n_pos_neg_pairs": npairs, "permutation_p": p_perm,
                                 "overall_auc": float(roc_auc_score(yt, pt))}
    print(f"Within-stratum AUC (width x quality) {auc_ws:.3f} over {npairs} pairs, permutation p={p_perm:.4f}")

    b = T[T["width_bucket"] == 1850]
    if b["label"].nunique() == 2:
        auc_b = roc_auc_score(b["label"], b["prob"])
        perm_b = [roc_auc_score(rng.permutation(b["label"].values), b["prob"]) for _ in range(N_PERM)]
        out["bucket_1850"] = {"n": int(len(b)), "gon_pos_pct": float(100 * b["label"].mean()), "auc": float(auc_b),
                              "permutation_p": float((np.sum(np.array(perm_b) >= auc_b) + 1) / (N_PERM + 1)),
                              **{k: v for k, v in binary_metrics(b["label"], b["prob"], thr).items()
                                 if k in ("accuracy", "sensitivity", "specificity", "balanced_accuracy")}}
        print(f"1850-1899 px bucket: n={len(b)}, AUC {auc_b:.3f}, permutation p={out['bucket_1850']['permutation_p']:.4f}")

    # E seed 2024 without the largest test patient
    if 2024 in config.RUNS:
        d24 = os.path.join(config.RESULTS_DIR, "internal", "seed2024")
        if os.path.exists(os.path.join(d24, "test_predictions_image_level.csv")):
            ti = pd.read_csv(os.path.join(d24, "test_predictions_image_level.csv"))
            with open(os.path.join(d24, "metrics.json")) as f:
                m24 = json.load(f)
            big = ti["patient"].value_counts().idxmax()
            nbig = int(ti["patient"].value_counts().max())
            k = ti[ti["patient"] != big]
            kp = k.groupby("patient", as_index=False).agg(label=("label", "first"), prob=("prob", "mean"))
            tp = ti.groupby("patient", as_index=False).agg(label=("label", "first"), prob=("prob", "mean"))
            out["seed2024_without_largest_patient"] = {
                "patient": int(big), "n_images_removed": nbig,
                "label_of_removed_patient": int(ti.loc[ti["patient"] == big, "label"].iloc[0]),
                "image_all": binary_metrics(ti["label"], ti["prob"], m24["calibrated_image_threshold"]),
                "image_without": binary_metrics(k["label"], k["prob"], m24["calibrated_image_threshold"]),
                "patient_all": binary_metrics(tp["label"], tp["prob"], m24["calibrated_patient_threshold"]),
                "patient_without": binary_metrics(kp["label"], kp["prob"], m24["calibrated_patient_threshold"]),
            }
            e = out["seed2024_without_largest_patient"]
            print(f"\nSeed 2024 without patient {big} ({nbig} images, label {e['label_of_removed_patient']}): "
                  f"image AUC {e['image_all']['auc']:.3f} -> {e['image_without']['auc']:.3f}, "
                  f"accuracy {e['image_all']['accuracy']:.3f} -> {e['image_without']['accuracy']:.3f}")

    save_json(out, os.path.join(out_dir, "shortcut.json"))
    print(f"Saved -> {out_dir}")


if __name__ == "__main__":
    main()
