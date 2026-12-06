"""
29_operating_points.py -- threshold-free and fixed-operating-point metrics for the external
datasets (revision 3).

The HYGD threshold is not a valid clinical threshold for other sites (prevalence and case
mix differ), so external performance is summarized without it:
  - ROC-AUC and PR-AUC (average precision), with the prevalence as the PR baseline
  - sensitivity at 90% and 95% specificity, specificity at 90% and 95% sensitivity
    (operating points read off each dataset's own ROC curve, i.e. an oracle threshold,
    which favours the model; reported for the ensemble and for the expert CDR alike)
Patient-clustered bootstrap 95% CIs (2,000 resamples) and the paired bootstrap difference
ensemble minus CDR.

CPU only, a few minutes. Needs steps 05, 06 and 17:
  results/external/origa_predictions.csv, results/cdr/origa_cdr_values.csv,
  results/revision/papila_cdr/papila_cdr_values.csv
Usage:
    python scripts/29_operating_points.py
Outputs: results/revision/operating_points/{operating_points.csv, operating_points.json}
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.stats import save_json

OUT = os.path.join(config.RESULTS_DIR, "revision", "operating_points")
N_BOOT = 2000


def sens_at_spec(y, s, spec):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= 1 - spec + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def spec_at_sens(y, s, sens):
    fpr, tpr, _ = roc_curve(y, s)
    ok = tpr >= sens - 1e-12
    return float(1 - fpr[ok].min()) if ok.any() else 0.0


def metrics(y, s):
    return {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s), "prevalence": float(np.mean(y)),
            "sens_at_spec90": sens_at_spec(y, s, 0.90), "sens_at_spec95": sens_at_spec(y, s, 0.95),
            "spec_at_sens90": spec_at_sens(y, s, 0.90), "spec_at_sens95": spec_at_sens(y, s, 0.95)}


def evaluate(df, name):
    """df: label, patient, ens, cdr."""
    y = df["label"].values.astype(int)
    point = {k: metrics(y, df[k].values) for k in ["ens", "cdr"]}
    groups = {k: g.index.values for k, g in df.groupby("patient")}
    keys = np.array(list(groups))
    rng = np.random.default_rng(config.EVAL["bootstrap_seed"])
    boots = {k: [] for k in ["ens", "cdr", "diff"]}
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        me, mc = metrics(yy, df["ens"].values[idx]), metrics(yy, df["cdr"].values[idx])
        boots["ens"].append(me); boots["cdr"].append(mc)
        boots["diff"].append({m: me[m] - mc[m] for m in me if m != "prevalence"})
    out, rows = {"n_images": int(len(df)), "n_patients": int(len(keys))}, []
    for m in point["ens"]:
        if m == "prevalence":
            out["prevalence"] = point["ens"][m]
            continue
        r = {"dataset": name, "metric": m}
        for k in ["ens", "cdr"]:
            v = np.array([b[m] for b in boots[k]])
            r[f"{k}"] = point[k][m]
            r[f"{k}_ci_low"], r[f"{k}_ci_high"] = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
        d = np.array([b[m] for b in boots["diff"]])
        r["diff"] = point["ens"][m] - point["cdr"][m]
        r["diff_ci_low"], r["diff_ci_high"] = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        r["diff_p"] = float(min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d))))
        rows.append(r)
        out[m] = r
    return out, rows


def main():
    os.makedirs(OUT, exist_ok=True)
    R = config.RESULTS_DIR
    org = pd.read_csv(os.path.join(R, "external", "origa_predictions.csv"))
    cdr = pd.read_csv(os.path.join(R, "cdr", "origa_cdr_values.csv"))
    o = org.merge(cdr[["Filename", "cdr"]], left_on="image_name", right_on="Filename")
    o = pd.DataFrame({"label": o["label"].astype(int), "patient": np.arange(len(o)), "ens": o["prob"], "cdr": o["cdr"]})
    p = pd.read_csv(os.path.join(R, "revision", "papila_cdr", "papila_cdr_values.csv")).dropna(subset=["cdr"])
    p = pd.DataFrame({"label": p["label"].astype(int), "patient": p["patient"], "ens": p["prob"], "cdr": p["cdr"]}).reset_index(drop=True)
    res, rows = {}, []
    for name, d in [("origa", o), ("papila", p)]:
        res[name], r = evaluate(d, name)
        rows += r
        print(f"\n{name.upper()}  ({res[name]['n_images']} images, prevalence {res[name]['prevalence']:.3f})")
        print(f"  {'metric':16s} {'ensemble':>22s} {'expert CDR':>22s} {'difference':>24s}")
        for x in r:
            print(f"  {x['metric']:16s} {x['ens']:.3f} ({x['ens_ci_low']:.3f}-{x['ens_ci_high']:.3f})   "
                  f"{x['cdr']:.3f} ({x['cdr_ci_low']:.3f}-{x['cdr_ci_high']:.3f})   "
                  f"{x['diff']:+.3f} ({x['diff_ci_low']:+.3f} to {x['diff_ci_high']:+.3f})")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "operating_points.csv"), index=False)
    save_json(res, os.path.join(OUT, "operating_points.json"))
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
