"""
28_size_balance_curve.py -- why did small training subsets transfer better: training-set
size or class balance? (revision 3)

Step 27 found that every 108-image subset (54 GON+ / 54 GON-) transferred better than the
full development set (597 images, 73% GON+). The subsets differ from the full set in two
ways at once: size and class balance. (The full model already used a class-weighted focal
loss, so balance here means the composition of the training data, not the loss.)

This script crosses the two factors on random development subsets:
  balance   "balanced" (50% GON+) or "natural" (the development prevalence, 73% GON+)
  size      108, 216 and 322 images (322 = every GON- development image plus as many GON+)
plus the full set (597, natural; the step-26 baseline, re-used). Every draw trains a
five-fold ResNet50 ensemble with the step-26/27 recipe (same folds, same training seeds)
and is evaluated on the HYGD test set, ORIGA and PAPILA without adaptation. The balanced
108-image draws of step 27 (random group) are re-used.

Analysis: mean ± SD per cell, and a draw-level linear model
    AUC ~ balanced + log2(size)
with OLS standard errors (draws from one development set overlap, so treat p-values as
descriptive).

Resumable: finished draws are skipped; checkpoints are deleted after each draw.
Needs: steps 26 and 27.
Usage:
    python scripts/28_size_balance_curve.py                # 5 draws per cell
    python scripts/28_size_balance_curve.py --n-draws 3    # quicker
Time on a GTX 1050 Ti: about 8-9 h for 5 draws per cell (larger subsets take longer).
Outputs: results/revision/size_balance/{draws.csv, preds/*.npz, size_balance.json}
"""
import os
import sys
import argparse
import importlib.util

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config
from hygd.external import build_papila_df, build_origa_df, compute_reference_color_stats
from hygd.stats import save_json

spec = importlib.util.spec_from_file_location("c27", os.path.join(HERE, "27_matched_control.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
V = C.V

OUT = os.path.join(config.RESULTS_DIR, "revision", "size_balance")
PREV27 = os.path.join(config.RESULTS_DIR, "revision", "matched_control", "preds")
SIZES = [108, 216, 322]


def subset(dev_p, size, balance, seed):
    rng = np.random.default_rng(seed)
    pos = dev_p.index[dev_p["Label"] == "GON+"].values
    neg = dev_p.index[dev_p["Label"] == "GON-"].values
    if balance == "balanced":
        n_pos = n_neg = size // 2
    else:
        n_pos = int(round(size * len(pos) / (len(pos) + len(neg))))
        n_neg = size - n_pos
    n_neg = min(n_neg, len(neg))
    return dev_p.loc[sorted(rng.choice(pos, n_pos, replace=False).tolist() + rng.choice(neg, n_neg, replace=False).tolist())]


def ols(D, y):
    X = np.column_stack([np.ones(len(D)), (D["balance"] == "balanced").astype(float), np.log2(D["size"].values)])
    b, *_ = np.linalg.lstsq(X, D[y].values, rcond=None)
    r = D[y].values - X @ b
    dof = len(D) - X.shape[1]
    cov = (r @ r / dof) * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    p = 2 * stats.t.sf(np.abs(b / se), dof)
    return {n: {"coef": float(b[i]), "se": float(se[i]), "p": float(p[i])}
            for i, n in enumerate(["intercept", "balanced_vs_natural", "per_doubling_of_size"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-draws", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")

    sp = pd.read_csv(os.path.join(config.RUNS[config.REFERENCE_SEED], "labels_with_splits.csv"))
    sp["path"] = [os.path.join(config.HYGD_IMAGES_DIR, n) for n in sp["Image Name"]]
    sp["y"] = (sp["Label"] == "GON+").astype(int)
    pp = build_papila_df(config.PAPILA_ROOT)
    og = build_origa_df(config.ORIGA_LABELS_CSV, config.ORIGA_IMAGES_DIR)
    ext = {"papila": pd.DataFrame({"path": [os.path.join(config.PAPILA_ROOT, "FundusImages", n) for n in pp["Image Name"]],
                                   "y": (pp["Label"] == "GON+").astype(int)}),
           "origa": pd.DataFrame({"path": og["image_path"], "y": og["label"].astype(int)})}
    rm, rs, _ = compute_reference_color_stats(config.HYGD_IMAGES_DIR, config.EVAL["n_color_reference_samples"])
    dev_p, _ = V.propensity_strata(sp)
    yt = sp.loc[sp["split"] == "test", "y"].values

    plan = []
    for balance in ["balanced", "natural"]:
        for size in SIZES:
            for i in range(args.n_draws):
                plan.append((balance, size, 2000 + 100 * SIZES.index(size) + i + (50 if balance == "natural" else 0)))

    def pred_file(balance, size, seed):
        if balance == "balanced" and size == 108:            # re-use step-27 random draws
            f27 = os.path.join(PREV27, f"random_s{1000 + (seed % 100)}.npz")
            if os.path.exists(f27):
                return f27
        return os.path.join(OUT, "preds", f"{balance}_n{size}_s{seed}.npz")

    todo = [d for d in plan if not os.path.exists(pred_file(*d))]
    if todo:
        print(f"{len(todo)} draws to train; loading images (once) ...")
        imgs = V.load_all(sp["path"], C.CFG, False, None, "HYGD")
        ext_imgs = {k: V.load_all(e["path"], C.CFG, True, (rm, rs), k) for k, e in ext.items()}

    rows = []
    for balance, size, seed in plan:
        f = pred_file(balance, size, seed)
        if not os.path.exists(f):
            sub = subset(dev_p, size, balance, seed)
            print(f"\n=== {balance}, {size} images ({int((sub['Label'] == 'GON+').sum())} GON+), seed {seed} ===", flush=True)
            P = C.run_draw(sub["Image Name"].tolist(), sp, imgs, ext_imgs, device, f"{balance}_n{size}_s{seed}")
            np.savez(f, names=np.array(sub["Image Name"].tolist()), **P)
        P = np.load(f, allow_pickle=True)
        r = {"balance": balance, "size": size, "seed": seed, "hygd_test": roc_auc_score(yt, P["test"]),
             "origa": roc_auc_score(ext["origa"]["y"], P["origa"]), "papila": roc_auc_score(ext["papila"]["y"], P["papila"])}
        rows.append(r)
        print(f"  {balance:8s} n={size:3d} seed {seed}: HYGD test {r['hygd_test']:.3f} | ORIGA {r['origa']:.3f} | "
              f"PAPILA {r['papila']:.3f}", flush=True)

    # full set (natural, 597): step-26 baseline
    v = os.path.join(config.RESULTS_DIR, "revision", "variants", "variants.json")
    if os.path.exists(v):
        import json
        b = json.load(open(v))["baseline"]
        rows.append({"balance": "natural", "size": 597, "seed": -1, "hygd_test": b["hygd_test"]["auc"],
                     "origa": b["origa"]["auc"], "papila": b["papila"]["auc"]})
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "draws.csv"), index=False)

    print("\nMean ± SD by cell:")
    summ = D.groupby(["balance", "size"])[["hygd_test", "origa", "papila"]].agg(["mean", "std", "count"]).round(4)
    print(summ.to_string())
    out = {"cells": {}, "ols": {}}
    for (bal, size), g in D.groupby(["balance", "size"]):
        out["cells"][f"{bal}_{size}"] = {k: {"mean": float(g[k].mean()), "sd": float(g[k].std(ddof=1)) if len(g) > 1 else 0.0,
                                             "n": int(len(g))} for k in ["hygd_test", "origa", "papila"]}
    Dm = D[D["size"] < 597]
    print("\nLinear model AUC ~ balanced + log2(size)  (subsets only; descriptive p-values)")
    for k in ["hygd_test", "origa", "papila"]:
        out["ols"][k] = ols(Dm, k)
        o = out["ols"][k]
        print(f"  {k:10s} balanced {o['balanced_vs_natural']['coef']:+.3f} (p {o['balanced_vs_natural']['p']:.3f}) | "
              f"per doubling {o['per_doubling_of_size']['coef']:+.3f} (p {o['per_doubling_of_size']['p']:.3f})")
    save_json(out, os.path.join(OUT, "size_balance.json"))
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
