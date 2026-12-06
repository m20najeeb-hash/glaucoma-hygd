"""
14_imagenet_baseline.py -- few-shot PAPILA adaptation starting from ImageNet weights
(revision, reviewer item M2).

Question: does HYGD training give features that transfer better than ImageNet features?
Step 07 adapted the HYGD-trained ResNet50 (fold 0). This script repeats exactly the
same experiment -- same fixed evaluation set, same calibration draws (same seeds),
same preprocessing, same training settings -- but starts from the ImageNet-pretrained
ResNet50 that HYGD training itself started from, with a freshly initialised head.

Modes (as in step 07): head_only, block_head_bnfrozen, block_head_bntrain.
Paired comparison: HYGD start vs ImageNet start for each mode, over the 15 draws
(3 calibration sizes x 5 repeats), Wilcoxon signed-rank test.

Needs: step 07 finished (results/adaptation/part2_all_runs.csv), PAPILA, HYGD images
(colour reference), the timm ImageNet weights (downloaded once by timm, already cached
if you trained the models on this machine).
Usage:
    python scripts/14_imagenet_baseline.py            # train and evaluate (1-2 h)
    python scripts/14_imagenet_baseline.py --reuse    # only redo the summary/paired tests from all_runs.csv
Outputs: results/revision/imagenet_baseline/{all_runs.csv, summary.csv, paired.csv, results.json}
Run time: about 1-2 h on a GTX 1050 Ti.
"""
import os
import sys
import json
import importlib.util

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
from scipy import stats
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config

spec = importlib.util.spec_from_file_location("adapt07", os.path.join(HERE, "07_adaptation.py"))
A7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A7)

MODES = ["head_only", "block_head_bnfrozen", "block_head_bntrain"]


def imagenet_model(dropout, device):
    net = timm.create_model("resnet50", pretrained=True, num_classes=0)
    return nn.Sequential(net, nn.Sequential(nn.Dropout(dropout), nn.Linear(net.num_features, 1))).to(device)


def main():
    cfg = A7.CONFIG
    out_dir = os.path.join(config.RESULTS_DIR, "revision", "imagenet_baseline")
    os.makedirs(out_dir, exist_ok=True)
    hygd_runs_csv = os.path.join(cfg["out_dir"], "part2_all_runs.csv")
    assert os.path.exists(hygd_runs_csv), "run scripts/07_adaptation.py first"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")

    ref_mean, ref_std = A7.compute_reference_color_stats(cfg["hygd_images_dir"], cfg["n_color_reference_samples"])
    img_size = config.TRAIN["img_size"]
    df = A7.build_papila_df(cfg["papila_root"])
    cache = A7.preprocess_cache(df, img_size, cfg, ref_mean, ref_std, "PAPILA")

    # identical fixed evaluation set and calibration draws to step 07
    pat = df.groupby("patient")["label"].max().reset_index()
    pool, ev = train_test_split(pat, test_size=cfg["eval_fraction"], stratify=pat["label"], random_state=cfg["seed"])
    ev_idx = df.index[df["patient"].isin(ev["patient"])].tolist()
    ev_y = df.loc[ev_idx, "label"].values
    ev_loader = DataLoader(A7.CachedDS([cache[i] for i in ev_idx], ev_y, A7.eval_tf()),
                           batch_size=cfg["batch_size"], shuffle=False)
    print(f"Fixed eval set: {len(ev)} patients, {len(ev_idx)} eyes (GON+ {int(ev_y.sum())})")

    rows = []
    n_total = len(pat)
    reuse = os.path.join(out_dir, "all_runs.csv")
    if "--reuse" in sys.argv and os.path.exists(reuse):
        print(f"--reuse: loading finished runs from {reuse} (no training)")
        cfg = dict(cfg, calib_fractions=[])          # skip the training loop
        rows = pd.read_csv(reuse).to_dict("records")
    for frac in cfg["calib_fractions"]:
        n_cal = int(round(frac * n_total))
        for r in range(cfg["n_repeats"]):
            seed = cfg["seed"] + 1000 * r + int(frac * 100)
            if n_cal >= len(pool):
                cal_pat = pool
            else:
                cal_pat, _ = train_test_split(pool, train_size=n_cal, stratify=pool["label"], random_state=seed)
            cal_idx = df.index[df["patient"].isin(cal_pat["patient"])].tolist()
            cal_imgs = [cache[i] for i in cal_idx]
            cal_y = df.loc[cal_idx, "label"].values
            for mode in MODES:
                A7.set_seed(seed)
                model = imagenet_model(cfg["dropout"], device)
                A7.finetune(model, "resnet50", mode, cal_imgs, cal_y, cfg, device)
                p_ev = A7.predict(model, ev_loader, device, cfg["use_tta"])
                m = A7.metrics(ev_y, p_ev, cfg["threshold_hygd"], cfg["ece_bins"])
                rows.append({"fraction": frac, "repeat": r, "mode": mode, "init": "imagenet",
                             "n_cal_patients": len(cal_pat), "n_cal_eyes": len(cal_idx), **m})
                print(f"  frac {frac:.2f} rep {r} {mode:20s} ImageNet start AUC {m['auc']:.4f}")
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "all_runs.csv"), index=False)

    summ = []
    for (frac, mode), g in res.groupby(["fraction", "mode"], sort=False):
        s = {"fraction": frac, "mode": mode, "init": "imagenet", "n": len(g)}
        for k in ["auc", "bal_acc", "spec", "ece", "brier"]:
            s[f"{k}_mean"], s[f"{k}_sd"] = g[k].mean(), g[k].std(ddof=1)
        summ.append(s)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    # paired comparison with the HYGD-initialised runs of step 07
    hy = pd.read_csv(hygd_runs_csv)
    merged = res.merge(hy[["fraction", "repeat", "mode", "auc", "bal_acc"]], on=["fraction", "repeat", "mode"],
                       suffixes=("_imagenet", "_hygd"))
    paired = []
    print("\nHYGD start vs ImageNet start (same draws):")
    for mode in MODES:
        g = merged[merged["mode"] == mode]
        d = g["auc_hygd"] - g["auc_imagenet"]
        p = float(stats.wilcoxon(d).pvalue) if len(d) > 1 and np.any(d != 0) else 1.0
        entry = {"mode": mode, "n_pairs": int(len(d)), "mean_delta_auc_hygd_minus_imagenet": float(d.mean()),
                 "n_hygd_higher": int((d > 0).sum()), "wilcoxon_p": p}
        for frac, gf in g.groupby("fraction"):
            entry[f"auc_hygd_{int(frac * 100)}"] = float(gf["auc_hygd"].mean())
            entry[f"auc_imagenet_{int(frac * 100)}"] = float(gf["auc_imagenet"].mean())
        paired.append(entry)
        print(f"  {mode:22s} mean dAUC {d.mean():+.4f}, HYGD higher in {int((d > 0).sum())}/{len(d)}, p={p:.4f}")
    pd.DataFrame(paired).to_csv(os.path.join(out_dir, "paired.csv"), index=False)
    print("\nImageNet start, mean ± SD AUC:")
    for _, s in summ.iterrows():
        print(f"  {s['fraction'] * 100:>4.0f}% {s['mode']:22s} {s['auc_mean']:.3f} ± {s['auc_sd']:.3f}")
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"summary": summ.to_dict("records"), "paired": paired}, f, indent=2)
    print(f"Done -> {out_dir}")


if __name__ == "__main__":
    main()
