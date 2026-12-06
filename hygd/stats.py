"""
hygd/stats.py -- statistics used throughout the paper.

wilson_ci, bootstrap_auc_acc_ci, full_report and quality_stratified_report
are copied verbatim from Fmodel_v5_final.py; the remaining functions come
from final_checks.py / external_adaptation_phase1.py.
"""

import os
import json
import math

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix, accuracy_score,
    classification_report, matthews_corrcoef,
)


def wilson_ci(successes: int, n: int, z: float = 1.96):
    """Wilson score interval for a binomial proportion. Correct choice for
    sensitivity/specificity, especially near 0%/100% where a naive
    bootstrap CI degenerates to zero width."""
    if n == 0:
        return float("nan"), float("nan")
    phat = successes / n
    denom = 1 + z ** 2 / n
    center = (phat + z ** 2 / (2 * n)) / denom
    margin = (z * math.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2))) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def bootstrap_auc_acc_ci(y_true, y_prob, threshold, n_bootstrap, seed):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    n = len(y_true)
    aucs, accs = [], []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))
        accs.append(accuracy_score(yt, (yp >= threshold).astype(int)))
    auc_lo, auc_hi = np.percentile(aucs, [2.5, 97.5]) if aucs else (float("nan"), float("nan"))
    acc_lo, acc_hi = np.percentile(accs, [2.5, 97.5]) if accs else (float("nan"), float("nan"))
    return {
        "auc_ci": (float(auc_lo), float(auc_hi)),
        "accuracy_ci": (float(acc_lo), float(acc_hi)),
        "n_valid_resamples": len(aucs),
    }


def full_report(y_true, y_prob, threshold, split_name: str, n_bootstrap: int, seed: int, out_dir: str):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    auc = roc_auc_score(y_true, y_prob)
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    sens_lo, sens_hi = wilson_ci(int(tp), int(tp + fn))
    spec_lo, spec_hi = wilson_ci(int(tn), int(tn + fp))
    boot = bootstrap_auc_acc_ci(y_true, y_prob, threshold, n_bootstrap, seed)

    report_str = classification_report(y_true, y_pred, target_names=["GON-", "GON+"], digits=4, zero_division=0)

    print(f"\n=== {split_name} (threshold={threshold:.4f}, N={len(y_true)}) ===")
    print(f"AUC:         {auc:.4f}  (bootstrap 95% CI: {boot['auc_ci'][0]:.4f}-{boot['auc_ci'][1]:.4f})")
    print(f"Accuracy:    {acc:.4f}  (bootstrap 95% CI: {boot['accuracy_ci'][0]:.4f}-{boot['accuracy_ci'][1]:.4f})")
    print(f"Sensitivity: {sens:.4f}  (Wilson 95% CI: {sens_lo:.4f}-{sens_hi:.4f})")
    print(f"Specificity: {spec:.4f}  (Wilson 95% CI: {spec_lo:.4f}-{spec_hi:.4f})")
    print(f"MCC:         {mcc:.4f}")
    print(f"Confusion matrix [[TN FP][FN TP]]: [[{tn} {fp}][{fn} {tp}]]")
    print(report_str)

    safe_name = split_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    with open(os.path.join(out_dir, f"classification_report_{safe_name}.txt"), "w") as f:
        f.write(f"{split_name} (threshold={threshold:.4f})\n\n")
        f.write(f"AUC: {auc:.4f} (95% CI {boot['auc_ci'][0]:.4f}-{boot['auc_ci'][1]:.4f})\n")
        f.write(f"Accuracy: {acc:.4f} (95% CI {boot['accuracy_ci'][0]:.4f}-{boot['accuracy_ci'][1]:.4f})\n")
        f.write(f"Sensitivity: {sens:.4f} (Wilson 95% CI {sens_lo:.4f}-{sens_hi:.4f})\n")
        f.write(f"Specificity: {spec:.4f} (Wilson 95% CI {spec_lo:.4f}-{spec_hi:.4f})\n")
        f.write(f"MCC: {mcc:.4f}\n\n")
        f.write(report_str)

    return {
        "auc": float(auc), "accuracy": float(acc), "mcc": float(mcc),
        "sensitivity": float(sens), "specificity": float(spec),
        "sensitivity_wilson_ci": (float(sens_lo), float(sens_hi)),
        "specificity_wilson_ci": (float(spec_lo), float(spec_hi)),
        "auc_bootstrap_ci": boot["auc_ci"],
        "accuracy_bootstrap_ci": boot["accuracy_ci"],
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "classification_report": classification_report(
            y_true, y_pred, target_names=["GON-", "GON+"], digits=4, zero_division=0, output_dict=True),
    }


def quality_stratified_report(test_preds_df, raw_labels_csv, out_dir):
    raw = pd.read_csv(raw_labels_csv)
    raw = raw.loc[:, ~raw.columns.str.startswith("Unnamed")]
    raw.columns = [c.strip() for c in raw.columns]

    merged = test_preds_df.merge(raw[["Image Name", "Quality Score"]],
                                  left_on="image_name", right_on="Image Name", how="left")
    merged["quality_bucket"] = pd.cut(
        merged["Quality Score"], bins=[0, 4, 6, 8, 10],
        labels=["2-4 (poor)", "4-6 (fair)", "6-8 (good)", "8-10 (excellent)"])

    rows = []
    for bucket, sub in merged.groupby("quality_bucket", observed=True):
        if len(sub) < 5:
            continue
        y_true = sub["label"].values
        y_prob = sub["prob"].values
        pred = (y_prob >= 0.5).astype(int)
        acc = accuracy_score(y_true, pred)
        try:
            auc = roc_auc_score(y_true, y_prob)
        except ValueError:
            auc = float("nan")
        rows.append({"quality_bucket": str(bucket), "n": len(sub), "accuracy": float(acc), "auc": float(auc)})

    print("\n=== Quality-stratified test performance ===")
    for r in rows:
        print(f"  {r['quality_bucket']:20s} n={r['n']:3d}  acc={r['accuracy']:.4f}  auc={r['auc']:.4f}")

    with open(os.path.join(out_dir, "quality_stratified_report.json"), "w") as f:
        json.dump(rows, f, indent=2)
    return rows


# ---------------------------------------------------------------------
# Added for the final analyses (final_checks.py / adaptation scripts)
# ---------------------------------------------------------------------
def binary_metrics(y, p, thr):
    """Point metrics at a threshold (no intervals)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return {
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "accuracy": float((tp + tn) / len(y)), "sensitivity": float(sens), "specificity": float(spec),
        "balanced_accuracy": float((sens + spec) / 2), "mcc": float(matthews_corrcoef(y, pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "threshold": float(thr),
    }


def cluster_bootstrap(df, thr, n_boot, seed, cluster_col="patient"):
    """Resample whole patients (clusters) with replacement and recompute metrics.
    df needs columns: label, prob, <cluster_col>."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster_col)}
    keys = np.array(list(groups.keys()))
    out = {k: [] for k in ["auc", "accuracy", "sensitivity", "specificity", "mcc"]}
    for _ in range(n_boot):
        sample = pd.concat([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        if sample["label"].nunique() < 2:
            continue
        m = binary_metrics(sample["label"], sample["prob"], thr)
        for k in out:
            out[k].append(m[k])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in out.items()}


def brier_ece(y, p, n_bins=10):
    """Brier score, expected calibration error (equal-width bins) and the
    reliability-diagram points (mean predicted, observed fraction, n)."""
    y = np.asarray(y).astype(float)
    p = np.asarray(p).astype(float)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece, bins = 0.0, []
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        conf, frac = p[m].mean(), y[m].mean()
        ece += m.mean() * abs(frac - conf)
        bins.append((float(conf), float(frac), int(m.sum())))
    return brier, float(ece), bins


def threshold_youden(y, p):
    fpr, tpr, thr = roc_curve(np.asarray(y).astype(int), np.asarray(p).astype(float))
    return float(thr[np.argmax(tpr - fpr)])


# ---- fast DeLong (Sun & Xu, 2014) ----
def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong_test(y, p1, p2):
    """Paired DeLong test. Returns (auc1, auc2, two-sided p)."""
    y = np.asarray(y).astype(int)
    preds = np.vstack([np.asarray(p1, float), np.asarray(p2, float)])
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 1.0
    z = abs(aucs[0] - aucs[1]) / math.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(2 * sps.norm.sf(z))


def cluster_bootstrap_auc_diff(df, col1, col2, n_boot, seed):
    """Patient-clustered bootstrap of AUC(col1) - AUC(col2). Returns (CI, p)."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby("patient")}
    keys = np.array(list(groups.keys()))
    diffs = []
    for _ in range(n_boot):
        s = pd.concat([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        if s["label"].nunique() < 2:
            continue
        diffs.append(roc_auc_score(s["label"], s[col1]) - roc_auc_score(s["label"], s[col2]))
    diffs = np.array(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))), float(min(p, 1.0))


def save_json(obj, path):
    """JSON dump that tolerates numpy scalars and tuples."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
