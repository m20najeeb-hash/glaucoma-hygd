"""
19_papila_suspects.py -- PAPILA sensitivity analysis for the label mapping (revision).

In the main analysis PAPILA "suspect" eyes (Diagnosis = 2) were merged with glaucoma
eyes (Diagnosis = 1) as GON+. Reviewers may ask how much this choice matters, so this
script recomputes discrimination for three definitions:
  A  glaucoma + suspect vs healthy   (main analysis)
  B  glaucoma vs healthy             (suspect eyes excluded)
  C  suspect vs healthy              (glaucoma eyes excluded)
for the frozen ensemble without adaptation and for the expert-contour CDR, on all eyes
and on the fixed few-shot evaluation set of step 07. AUCs carry patient-clustered
bootstrap CIs; sensitivity/specificity for the ensemble use the HYGD threshold.
No GPU needed.

Needs: steps 05 and 17; PAPILA clinical spreadsheets (for the original diagnosis codes).
Usage:
    python scripts/19_papila_suspects.py
Output: results/revision/papila_suspects.json
"""
import os
import sys
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.stats import binary_metrics, cluster_bootstrap, save_json

DEFS = {"A_glaucoma_plus_suspect_vs_healthy": (1, 2),
        "B_glaucoma_vs_healthy": (1,),
        "C_suspect_vs_healthy": (2,)}


PAPILA_COLUMNS = ["ID", "Age", "Gender", "Diagnosis", "dioptre_1", "dioptre_2", "astigmatism",
                  "Phakic_Pseudophakic", "IOP_Pneumatic", "IOP_Perkins", "Pachymetry", "Axial_Length", "VF_MD"]


def papila_diagnoses(root):
    """Original per-eye diagnosis codes (0 healthy, 1 glaucoma, 2 suspect); same parsing as hygd.external."""
    rows = []
    for fname, eye in [("patient_data_od.xlsx", "OD"), ("patient_data_os.xlsx", "OS")]:
        raw = pd.read_excel(os.path.join(root, "ClinicalData", fname), header=None, skiprows=3)
        raw = raw.iloc[:, :len(PAPILA_COLUMNS)]
        raw.columns = PAPILA_COLUMNS
        raw = raw.dropna(subset=["ID"]).copy()
        n = raw["ID"].astype(str).str.extract(r"(\d+)")[0].astype(int)
        rows.append(pd.DataFrame({"image_name": [f"RET{k:03d}{eye}.jpg" for k in n],
                                  "Diagnosis": pd.to_numeric(raw["Diagnosis"], errors="coerce").values}))
    return pd.concat(rows, ignore_index=True)


def auc_block(d, col, thr, nb, bs):
    x = pd.DataFrame({"patient": d["patient"].values, "label": d["y"].values, "prob": d[col].values})
    out = {"n_eyes": int(len(x)), "n_pos": int(x["label"].sum()), "auc": float(roc_auc_score(x["label"], x["prob"])),
           "auc_cluster_ci": cluster_bootstrap(x, 0.5 if thr is None else thr, nb, bs)["auc"]}
    if thr is not None:
        m = binary_metrics(x["label"], x["prob"], thr)
        out.update({k: m[k] for k in ("sensitivity", "specificity", "accuracy", "mcc")})
    return out


def main():
    ev = config.EVAL
    nb, bs = ev["n_bootstrap"], ev["bootstrap_seed"]
    thr = 0.4341
    pred = pd.read_csv(os.path.join(config.RESULTS_DIR, "external", "papila_predictions.csv"))
    cdr = pd.read_csv(os.path.join(config.RESULTS_DIR, "revision", "papila_cdr", "papila_cdr_values.csv"))
    diag = papila_diagnoses(config.PAPILA_ROOT)
    df = pred.merge(cdr[["image_name", "cdr"]], on="image_name").merge(diag, on="image_name")
    assert len(df) == len(pred), "could not match every PAPILA eye to its diagnosis"
    counts = df["Diagnosis"].value_counts().to_dict()
    out = {"n_eyes": int(len(df)),
           "eyes_by_diagnosis": {"healthy_0": int(counts.get(0, 0)), "glaucoma_1": int(counts.get(1, 0)),
                                 "suspect_2": int(counts.get(2, 0))}}
    print(f"PAPILA eyes: healthy {out['eyes_by_diagnosis']['healthy_0']}, glaucoma {out['eyes_by_diagnosis']['glaucoma_1']}, "
          f"suspect {out['eyes_by_diagnosis']['suspect_2']}")

    # fixed few-shot evaluation set (same construction as step 07)
    cfg = config.ADAPTATION
    pat = df.groupby("patient")["label"].max().reset_index()
    _, evp = train_test_split(pat, test_size=cfg["eval_fraction"], stratify=pat["label"], random_state=cfg["seed"])
    in_eval = df["patient"].isin(evp["patient"])

    for subset, mask in [("all_eyes", np.ones(len(df), bool)), ("fixed_eval_set", in_eval.values)]:
        out[subset] = {}
        for name, pos_codes in DEFS.items():
            d = df[mask & df["Diagnosis"].isin((0,) + pos_codes)].copy()
            d["y"] = d["Diagnosis"].isin(pos_codes).astype(int)
            out[subset][name] = {"ensemble_no_adaptation": auc_block(d, "prob", thr, nb, bs),
                                 "expert_cdr": auc_block(d, "cdr", None, nb, bs)}
        print(f"\n{subset}:")
        for name, r in out[subset].items():
            e, c = r["ensemble_no_adaptation"], r["expert_cdr"]
            print(f"  {name:36s} n={e['n_eyes']:3d} (pos {e['n_pos']:3d})  ensemble AUC {e['auc']:.3f} "
                  f"({e['auc_cluster_ci'][0]:.3f}-{e['auc_cluster_ci'][1]:.3f}), spec {e['specificity']:.3f}  |  "
                  f"CDR AUC {c['auc']:.3f} ({c['auc_cluster_ci'][0]:.3f}-{c['auc_cluster_ci'][1]:.3f})")
    save_json(out, os.path.join(config.RESULTS_DIR, "revision", "papila_suspects.json"))
    print(f"\nSaved -> {os.path.join(config.RESULTS_DIR, 'revision', 'papila_suspects.json')}")


if __name__ == "__main__":
    main()
