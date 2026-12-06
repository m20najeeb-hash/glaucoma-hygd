"""
21_shortcut_external.py -- does the HYGD acquisition "shortcut" also fail outside HYGD? (revision 2)

Step 16 showed that acquisition properties alone predict the HYGD label (patient-grouped
CV AUC 0.96). If the ensemble partly relies on the same acquisition cues, a model built
only on those cues should also lose its discrimination on ORIGA and PAPILA. This script
tests that directly.

  A  Acquisition features for every ORIGA and PAPILA image (same definitions as step 16;
     the FundusQ-Net quality score exists only for HYGD, so the transferable model uses
     the 8 image-derived features: width, file size, mean R/G/B, green SD, sharpness,
     field-of-view fill).
  B  Acquisition-only logistic model trained on the HYGD development set (seed-42 split)
     -> AUC on the HYGD test set, ORIGA and PAPILA (patient-clustered bootstrap CIs).
     Also trained on all HYGD images (no test set needed for the external sets), and
     after standardizing each feature within its own dataset (removes the shift in
     location and scale, so only the direction of the HYGD feature-label relation is tested).
  C  Within each external set: patient-grouped 5-fold CV AUC of the acquisition features
     (is there a shortcut available inside ORIGA / PAPILA at all?).
  D  Covariate shift: standardized mean difference of every feature between HYGD and each
     external set.
  E  Agreement between the ensemble's external predictions (step 05) and the HYGD-trained
     acquisition model after within-dataset standardization (Spearman rho); the raw model
     gives a constant output outside HYGD.

CPU only, about 5-10 min (reading ~1,900 images).
Needs: step 16 (results/revision/shortcut/acquisition_features.csv), step 05 predictions.
Usage:
    python scripts/21_shortcut_external.py
Outputs: results/revision/shortcut_external/{external_features.csv, shortcut_external.json}
"""
import os
import sys
import importlib.util

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config
from hygd.stats import cluster_bootstrap, save_json

spec = importlib.util.spec_from_file_location("s16", os.path.join(HERE, "16_shortcut_analysis.py"))
S16 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S16)

FEATS8 = ["width", "file_kb", "mean_r", "mean_g", "mean_b", "sd_g", "sharpness", "fov_fill"]
OUT = os.path.join(config.RESULTS_DIR, "revision", "shortcut_external")


def papila_list():
    """Torch-free PAPILA list (same label rule as hygd.external: diagnosis 1 or 2 = GON+)."""
    cols = ["ID", "Age", "Gender", "Diagnosis"]
    rows = []
    for eye, fn in [("OD", "patient_data_od.xlsx"), ("OS", "patient_data_os.xlsx")]:
        raw = pd.read_excel(os.path.join(config.PAPILA_ROOT, "ClinicalData", fn), header=None, skiprows=3)
        raw = raw.iloc[:, :4]
        raw.columns = cols
        raw = raw.dropna(subset=["ID"])
        for _, r in raw.iterrows():
            n = int("".join(ch for ch in str(r["ID"]) if ch.isdigit()))
            d = pd.to_numeric(r["Diagnosis"], errors="coerce")
            rows.append({"name": f"RET{n:03d}{eye}.jpg", "patient": n, "y": int(d in (1, 2))})
    df = pd.DataFrame(rows)
    df["path"] = [os.path.join(config.PAPILA_ROOT, "FundusImages", n) for n in df["name"]]
    return df[df["path"].apply(os.path.exists)].reset_index(drop=True)


def origa_list():
    d = pd.read_csv(config.ORIGA_LABELS_CSV)
    df = pd.DataFrame({"name": d["Filename"], "y": d["Glaucoma"].astype(int)})
    df["patient"] = np.arange(len(df))
    df["path"] = [os.path.join(config.ORIGA_IMAGES_DIR, n) for n in df["name"]]
    return df[df["path"].apply(os.path.exists)].reset_index(drop=True)


def features(df, tag):
    cache = os.path.join(OUT, f"features_{tag}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache)
    rows = []
    for i, p in enumerate(df["path"]):
        rows.append(S16.image_features(p))
        if (i + 1) % 100 == 0:
            print(f"  {tag}: {i + 1}/{len(df)}")
    F = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    F.to_csv(cache, index=False)
    return F


def auc_with_ci(y, p, patients):
    d = pd.DataFrame({"label": y, "prob": p, "patient": patients})
    a = float(roc_auc_score(y, p))
    ci = cluster_bootstrap(d, 0.5, config.EVAL["n_bootstrap"], config.EVAL["bootstrap_seed"])["auc"]
    return {"auc": a, "ci": ci}


def fit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X, y)


def main():
    os.makedirs(OUT, exist_ok=True)
    hy = pd.read_csv(os.path.join(config.RESULTS_DIR, "revision", "shortcut", "acquisition_features.csv"))
    sp = pd.read_csv(os.path.join(config.RUNS[config.REFERENCE_SEED], "labels_with_splits.csv"))
    hy = hy.merge(sp[["Image Name", "split"]], on="Image Name")
    ext = {"origa": features(origa_list(), "origa"), "papila": features(papila_list(), "papila")}
    out = {"features": FEATS8}

    # B. HYGD-trained acquisition model
    dev, test = hy[hy["split"] == "dev"], hy[hy["split"] == "test"]
    m_dev = fit(dev[FEATS8].values, dev["y"].values)
    m_all = fit(hy[FEATS8].values, hy["y"].values)
    out["hygd_trained"] = {"hygd_test": auc_with_ci(test["y"].values, m_dev.predict_proba(test[FEATS8].values)[:, 1],
                                                    test["Patient"].values)}
    print(f"Acquisition-only model (8 features), trained on HYGD dev:")
    print(f"  HYGD test AUC {out['hygd_trained']['hygd_test']['auc']:.3f}")
    for k, E in ext.items():
        for tag, m in [("dev_model", m_dev), ("all_hygd_model", m_all)]:
            p = m.predict_proba(E[FEATS8].values)[:, 1]
            out["hygd_trained"][f"{k}_{tag}"] = auc_with_ci(E["y"].values, p, E["patient"].values)
            E[f"acq_prob_{tag}"] = p
        r = out["hygd_trained"][f"{k}_dev_model"]
        print(f"  {k.upper():6s} AUC {r['auc']:.3f} ({r['ci'][0]:.3f}-{r['ci'][1]:.3f})  "
              f"[all-HYGD model {out['hygd_trained'][f'{k}_all_hygd_model']['auc']:.3f}]")

    # B2. same model after standardizing every feature within its own dataset (removes the
    # location/scale shift, so only the direction of the HYGD feature-label relation is tested)
    def z(df_, ref):
        return (df_[FEATS8] - ref[FEATS8].mean()) / (ref[FEATS8].std() + 1e-9)
    m_z = make_pipeline(LogisticRegression(max_iter=5000)).fit(z(dev, dev).values, dev["y"].values)
    for k, E in ext.items():
        p = m_z.predict_proba(z(E, E).fillna(0).values)[:, 1]
        E["acq_prob_standardized"] = p
        out["hygd_trained"][f"{k}_within_dataset_standardized"] = auc_with_ci(E["y"].values, p, E["patient"].values)
        print(f"  {k.upper():6s} AUC after within-dataset standardization "
              f"{out['hygd_trained'][f'{k}_within_dataset_standardized']['auc']:.3f}")

    # C. shortcut available inside each external set?
    out["within_external_cv_auc"] = {}
    for k, E in ext.items():
        cols = [c for c in FEATS8 if E[c].std() > 0]          # constant features (e.g. width) dropped
        mu, sd = S16.grouped_cv_auc(E[cols].values.astype(float), E["y"].values, E["patient"].values)
        out["within_external_cv_auc"][k] = {"mean": mu, "sd": sd, "features_used": cols}
        print(f"  within-{k} grouped CV AUC of acquisition features: {mu:.3f} ± {sd:.3f}")

    # D. covariate shift
    out["smd_vs_hygd"] = {}
    for k, E in ext.items():
        out["smd_vs_hygd"][k] = {c: float((E[c].mean() - hy[c].mean()) / np.sqrt((E[c].var() + hy[c].var()) / 2 + 1e-12))
                                 for c in FEATS8}
    print("  standardized mean differences vs HYGD:")
    for c in FEATS8:
        print(f"    {c:10s} ORIGA {out['smd_vs_hygd']['origa'][c]:+6.2f}   PAPILA {out['smd_vs_hygd']['papila'][c]:+6.2f}")

    # E. agreement with the ensemble's external predictions
    out["spearman_with_ensemble"] = {}
    ed = os.path.join(config.RESULTS_DIR, "external")
    for k, fn, key in [("origa", "origa_predictions.csv", "name"), ("papila", "papila_predictions.csv", "name")]:
        f = os.path.join(ed, fn)
        if not os.path.exists(f):
            continue
        pr = pd.read_csv(f).rename(columns={"image_name": "name"})
        j = ext[k].merge(pr[["name", "prob"]], on="name")
        # the raw HYGD model is constant outside HYGD (features far out of range), so the
        # within-dataset standardized model is used for the correlation
        rho = float(spearmanr(j["acq_prob_standardized"], j["prob"]).correlation)
        out["spearman_with_ensemble"][k] = {"rho": rho, "n": int(len(j)), "model": "within-dataset standardized"}
        print(f"  {k}: Spearman(standardized acquisition model, ensemble) = {rho:.2f} (n={len(j)})")

    pd.concat([E.assign(dataset=k) for k, E in ext.items()]).to_csv(os.path.join(OUT, "external_features.csv"), index=False)
    save_json(out, os.path.join(OUT, "shortcut_external.json"))
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
