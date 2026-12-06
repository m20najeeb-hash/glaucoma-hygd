"""
27_matched_control.py -- is the ORIGA gain of acquisition-matched training due to removing
acquisition cues, or simply to training on fewer images? (revision 3)

Step 26 trained one ResNet50 ensemble on one acquisition-matched subset of 108 development
images (54 GON+, 54 GON-) and found lower internal AUC and higher ORIGA AUC than the full
baseline. A smaller training set can by itself change transfer, and 0.679 is a single draw.
This script repeats the experiment as a controlled comparison:

  matched   10 draws of the acquisition-matched subset (same propensity deciles as step 26,
            different random down-sampling seeds; seed 42 is the subset of step 26)
  random    10 draws of a random subset of the same size and class balance (54 GON+ and
            54 GON- development images), WITHOUT acquisition matching

Every draw trains a five-fold ResNet50 ensemble with the step-26 recipe (same folds, same
training seeds) and is evaluated on the HYGD test set, ORIGA and PAPILA without adaptation.
For each subset the acquisition properties' cross-validated AUC is also reported (matched
should be near 0.5, random near the full-data value). Group comparison: difference of the
mean AUC (bootstrap over draws, 95% CI) and the Mann-Whitney U test.

Checkpoints are deleted after each draw (only predictions are kept), so disk use stays small.
Resumable: finished draws are skipped.
Needs: steps 16 and 26 (acquisition features; same environment).
Usage:
    python scripts/27_matched_control.py                 # 10 + 10 draws
    python scripts/27_matched_control.py --n-draws 5     # quicker check
Time: about 12-15 min per draw on a GTX 1050 Ti (about 4-5 h for 20 draws).
Outputs: results/revision/matched_control/{draws.csv, preds/*.npz, matched_control.json}
"""
import os
import sys
import json
import shutil
import argparse
import importlib.util

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config
from hygd.common import load_ensemble_member
from hygd.external import build_papila_df, build_origa_df, compute_reference_color_stats
from hygd.stats import save_json

spec = importlib.util.spec_from_file_location("v26", os.path.join(HERE, "26_retrain_variants.py"))
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)

OUT = os.path.join(config.RESULTS_DIR, "revision", "matched_control")
TMP = os.path.join(os.path.dirname(config.RUNS[config.REFERENCE_SEED]), "variants", "_control_tmp")
CFG = V.VARIANTS["matched"]           # 384 px, full image, batch 16


def random_subset(dev_p, n_pos, n_neg, seed):
    rng = np.random.default_rng(seed)
    pos = dev_p.index[dev_p["Label"] == "GON+"].values
    neg = dev_p.index[dev_p["Label"] == "GON-"].values
    return dev_p.loc[sorted(rng.choice(pos, n_pos, replace=False).tolist() + rng.choice(neg, n_neg, replace=False).tolist())]


def run_draw(names, sp, imgs, ext_imgs, device, tag):
    """Train a 5-fold ResNet50 ensemble on the given development images; return test/external predictions."""
    allowed = set(names)
    dev_idx = np.where(sp["split"] == "dev")[0]
    te = np.where(sp["split"] == "test")[0]
    P = {"test": [], "origa": [], "papila": []}
    for fold in range(config.TRAIN["n_folds"]):
        ck = os.path.join(TMP, tag, f"resnet50_fold{fold}", "best_model.pt")
        os.makedirs(os.path.dirname(ck), exist_ok=True)
        tr = [i for i in dev_idx if sp.at[i, "fold"] != fold and sp.at[i, "Image Name"] in allowed]
        va = [i for i in dev_idx if sp.at[i, "fold"] == fold and sp.at[i, "Image Name"] in allowed]
        if len(set(sp["y"].values[va])) < 2:
            va = [i for i in dev_idx if sp.at[i, "fold"] == fold]
        print(f"    {tag} fold {fold}: train {len(tr)} / val {len(va)}", flush=True)
        V.train_fold(CFG, [imgs[i] for i in tr], sp["y"].values[tr], [imgs[i] for i in va], sp["y"].values[va],
                     ck, device, config.REFERENCE_SEED + fold)
        model, _, _, _ = load_ensemble_member(os.path.dirname(ck), config.TRAIN["dropout"], device)
        P["test"].append(V.predict(model, [imgs[i] for i in te], CFG["img_size"], device))
        for k in ["origa", "papila"]:
            P[k].append(V.predict(model, ext_imgs[k], CFG["img_size"], device))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    shutil.rmtree(os.path.join(TMP, tag), ignore_errors=True)
    return {k: np.mean(v, axis=0) for k, v in P.items()}


def boot_diff(a, b, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-draws", type=int, default=10)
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
    ref = V.balance(dev_p, seed=42)
    n_pos, n_neg = int((ref["Label"] == "GON+").sum()), int((ref["Label"] == "GON-").sum())
    print(f"subset size {len(ref)} ({n_pos} GON+, {n_neg} GON-)")

    plan = [("matched", 42 + i) for i in range(args.n_draws)] + [("random", 1000 + i) for i in range(args.n_draws)]
    todo = [d for d in plan if not os.path.exists(os.path.join(OUT, "preds", f"{d[0]}_s{d[1]}.npz"))]
    if todo:
        print("loading images (once) ...")
        imgs = V.load_all(sp["path"], CFG, False, None, "HYGD")
        ext_imgs = {k: V.load_all(e["path"], CFG, True, (rm, rs), k) for k, e in ext.items()}
    yt = sp.loc[sp["split"] == "test", "y"].values
    rows = []
    for group, seed in plan:
        f = os.path.join(OUT, "preds", f"{group}_s{seed}.npz")
        sub = V.balance(dev_p, seed=seed) if group == "matched" else random_subset(dev_p, n_pos, n_neg, seed)
        if not os.path.exists(f):
            print(f"\n=== {group} draw, seed {seed} ===", flush=True)
            P = run_draw(sub["Image Name"].tolist(), sp, imgs, ext_imgs, device, f"{group}_s{seed}")
            np.savez(f, names=np.array(sub["Image Name"].tolist()), **P)
        P = np.load(f, allow_pickle=True)
        r = {"group": group, "seed": seed, "n_images": int(len(sub)), "acq_cv_auc": V.acq_cv_auc(sub),
             "hygd_test": roc_auc_score(yt, P["test"]), "origa": roc_auc_score(ext["origa"]["y"], P["origa"]),
             "papila": roc_auc_score(ext["papila"]["y"], P["papila"])}
        rows.append(r)
        print(f"  {group:8s} seed {seed}: acquisition AUC {r['acq_cv_auc']:.3f} | HYGD test {r['hygd_test']:.3f} | "
              f"ORIGA {r['origa']:.3f} | PAPILA {r['papila']:.3f}", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "draws.csv"), index=False)

    out = {"n_draws_per_group": args.n_draws, "subset_size": int(len(ref)), "groups": {}, "matched_minus_random": {}}
    for g, d in D.groupby("group"):
        out["groups"][g] = {k: {"mean": float(d[k].mean()), "sd": float(d[k].std(ddof=1)), "min": float(d[k].min()),
                                "max": float(d[k].max())} for k in ["acq_cv_auc", "hygd_test", "origa", "papila"]}
    m, rnd = D[D["group"] == "matched"], D[D["group"] == "random"]
    print("\nMatched minus random (mean over draws):")
    for k in ["hygd_test", "origa", "papila", "acq_cv_auc"]:
        a, b = m[k].values, rnd[k].values
        u = mannwhitneyu(a, b, alternative="two-sided")
        out["matched_minus_random"][k] = {"delta": float(a.mean() - b.mean()), "ci95_bootstrap": boot_diff(a, b),
                                          "mannwhitney_p": float(u.pvalue),
                                          "random_draws_at_or_above_matched_mean": int((b >= a.mean()).sum())}
        e = out["matched_minus_random"][k]
        print(f"  {k:10s} matched {a.mean():.3f} ± {a.std(ddof=1):.3f} | random {b.mean():.3f} ± {b.std(ddof=1):.3f} | "
              f"delta {e['delta']:+.3f} (95% CI {e['ci95_bootstrap'][0]:+.3f} to {e['ci95_bootstrap'][1]:+.3f}), "
              f"Mann-Whitney p {e['mannwhitney_p']:.4f}")
    save_json(out, os.path.join(OUT, "matched_control.json"))
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
