"""
23_adaptation_ensemble.py -- few-shot PAPILA adaptation of the WHOLE ensemble (revision 2).

Step 07 adapted a single ensemble member (ResNet50, fold 0), and step 14 repeated it from
ImageNet weights. Reviewers asked whether the conclusions hold for the full ensemble.
This script adapts every member of the seed-42 ensemble (5 x ResNet50 + 5 x
EfficientNet-B3) with the paper's main mode (final stage + head trained, BatchNorm
statistics frozen; 15 epochs), averages the adapted members, and does the same from
ImageNet weights (same architectures, freshly initialized heads).

Same fixed evaluation set (98 patients, 196 eyes), same calibration draws (49/85/122
patients x 5 repeats, same seeds), same preprocessing and training settings as steps
07 and 14. Predictions on the evaluation set are saved for every member and draw, so
step 22 can bootstrap over evaluation patients.

Resumable: finished (member, init, draw) runs are skipped when the script is restarted.

Usage:
    python scripts/23_adaptation_ensemble.py                 # all 10 members, HYGD + ImageNet start
    python scripts/23_adaptation_ensemble.py --no-imagenet   # HYGD start only (half the time)
    python scripts/23_adaptation_ensemble.py --members resnet50_fold0 efficientnet_b3_fold0
Time: about 6-8 h on a GTX 1050 Ti for the full run (about 1.3 min per training).
Outputs: results/revision/adaptation_ensemble/{eval_set.csv, preds/*.npy, runs.csv,
         summary.csv, results.json}
"""
import os
import sys
import glob
import copy
import argparse
import importlib.util

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config
from hygd.stats import save_json

spec = importlib.util.spec_from_file_location("adapt07", os.path.join(HERE, "07_adaptation.py"))
A7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A7)

OUT = os.path.join(config.RESULTS_DIR, "revision", "adaptation_ensemble")
MODE = "block_head_bnfrozen"


def imagenet_model(backbone, dropout, device):
    net = timm.create_model(backbone, pretrained=True, num_classes=0)
    return nn.Sequential(net, nn.Sequential(nn.Dropout(dropout), nn.Linear(net.num_features, 1))).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="*", default=None, help="e.g. resnet50_fold0 (default: all 10)")
    ap.add_argument("--no-imagenet", action="store_true")
    ap.add_argument("--mode", default=MODE)
    args = ap.parse_args()

    cfg = A7.CONFIG
    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  mode={args.mode}")

    run_dirs = sorted(glob.glob(os.path.join(cfg["run_dir"], "*_fold*")))
    if args.members:
        run_dirs = [r for r in run_dirs if os.path.basename(r) in args.members]
    members = [os.path.basename(r) for r in run_dirs]
    inits = ["hygd"] if args.no_imagenet else ["hygd", "imagenet"]
    print(f"members: {members}\ninits: {inits}")

    ref_mean, ref_std = A7.compute_reference_color_stats(cfg["hygd_images_dir"], cfg["n_color_reference_samples"])
    img_size = config.TRAIN["img_size"]
    df = A7.build_papila_df(cfg["papila_root"])
    cache = A7.preprocess_cache(df, img_size, cfg, ref_mean, ref_std, "PAPILA")

    # identical fixed evaluation set and calibration draws to steps 07 / 14
    pat = df.groupby("patient")["label"].max().reset_index()
    pool, ev = train_test_split(pat, test_size=cfg["eval_fraction"], stratify=pat["label"], random_state=cfg["seed"])
    ev_idx = df.index[df["patient"].isin(ev["patient"])].tolist()
    ev_y = df.loc[ev_idx, "label"].values
    df.loc[ev_idx, ["image_name", "patient", "label"]].to_csv(os.path.join(OUT, "eval_set.csv"), index=False)
    ev_loader = DataLoader(A7.CachedDS([cache[i] for i in ev_idx], ev_y, A7.eval_tf()),
                           batch_size=cfg["batch_size"], shuffle=False)
    print(f"Fixed eval set: {len(ev)} patients, {len(ev_idx)} eyes (GON+ {int(ev_y.sum())})")

    draws = []
    for frac in cfg["calib_fractions"]:
        n_cal = int(round(frac * len(pat)))
        for r in range(cfg["n_repeats"]):
            seed = cfg["seed"] + 1000 * r + int(frac * 100)
            cal_pat = pool if n_cal >= len(pool) else train_test_split(
                pool, train_size=n_cal, stratify=pool["label"], random_state=seed)[0]
            draws.append((frac, r, seed, df.index[df["patient"].isin(cal_pat["patient"])].tolist(), len(cal_pat)))

    # zero-shot predictions of every member (no adaptation), for reference
    for name, rd in zip(members, run_dirs):
        f = os.path.join(OUT, "preds", f"{name}__zero_shot.npy")
        if not os.path.exists(f):
            model, _, _ = A7.load_member(rd, cfg, device)
            np.save(f, A7.predict(model, ev_loader, device, cfg["use_tta"]))
            del model

    n_total = len(members) * len(inits) * len(draws)
    k = 0
    for name, rd in zip(members, run_dirs):
        backbone = name.rsplit("_fold", 1)[0]
        base = None
        for init in inits:
            for frac, r, seed, cal_idx, n_pat in draws:
                k += 1
                f = os.path.join(OUT, "preds", f"{name}__{init}__{args.mode}__f{int(frac * 100)}_r{r}.npy")
                if os.path.exists(f):
                    continue
                cal_imgs = [cache[i] for i in cal_idx]
                cal_y = df.loc[cal_idx, "label"].values
                A7.set_seed(seed)
                if init == "hygd":
                    if base is None:
                        base, _, _ = A7.load_member(rd, cfg, device)
                    model = copy.deepcopy(base)
                else:
                    model = imagenet_model(backbone, cfg["dropout"], device)
                A7.finetune(model, backbone, args.mode, cal_imgs, cal_y, cfg, device)
                p = A7.predict(model, ev_loader, device, cfg["use_tta"])
                np.save(f, p)
                print(f"  [{k}/{n_total}] {name:22s} {init:8s} frac {frac:.2f} rep {r}  AUC {A7.metrics(ev_y, p, 0.5, 10)['auc']:.4f}")
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
        del base

    # collect: single members and the averaged ensemble per draw
    rows = []
    thr = cfg["threshold_hygd"]
    for init in inits:
        for frac, r, seed, cal_idx, n_pat in draws:
            P = []
            for name in members:
                p = np.load(os.path.join(OUT, "preds", f"{name}__{init}__{args.mode}__f{int(frac * 100)}_r{r}.npy"))
                P.append(p)
                rows.append({"init": init, "model": name, "fraction": frac, "repeat": r, "n_cal_patients": n_pat,
                             **A7.metrics(ev_y, p, thr, cfg["ece_bins"])})
            pe = np.mean(P, axis=0)
            np.save(os.path.join(OUT, "preds", f"ENSEMBLE__{init}__{args.mode}__f{int(frac * 100)}_r{r}.npy"), pe)
            rows.append({"init": init, "model": "ensemble", "fraction": frac, "repeat": r, "n_cal_patients": n_pat,
                         **A7.metrics(ev_y, pe, thr, cfg["ece_bins"])})
    zs = np.mean([np.load(os.path.join(OUT, "preds", f"{n}__zero_shot.npy")) for n in members], axis=0)
    np.save(os.path.join(OUT, "preds", "ENSEMBLE__zero_shot.npy"), zs)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "runs.csv"), index=False)

    summ = (res.groupby(["init", "model", "fraction"])[["auc", "bal_acc", "spec", "sens", "ece"]]
            .agg(["mean", "std"]).reset_index())
    summ.columns = ["_".join(c).strip("_") for c in summ.columns]
    summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    out = {"mode": args.mode, "members": members, "n_eval_eyes": int(len(ev_y)),
           "zero_shot_ensemble_auc": A7.metrics(ev_y, zs, thr, cfg["ece_bins"])["auc"], "ensemble": {}, "members_mean": {}}
    print(f"\nZero-shot ensemble on the fixed eval set: AUC {out['zero_shot_ensemble_auc']:.3f}")
    for init in inits:
        e = res[(res["init"] == init) & (res["model"] == "ensemble")]
        s = res[(res["init"] == init) & (res["model"] != "ensemble")]
        out["ensemble"][init] = {str(f): {"auc_mean": float(g["auc"].mean()), "auc_sd": float(g["auc"].std(ddof=1)),
                                          "bal_acc_mean": float(g["bal_acc"].mean())} for f, g in e.groupby("fraction")}
        out["members_mean"][init] = {str(f): {"auc_mean": float(g["auc"].mean()), "auc_sd_over_members": float(
            g.groupby("model")["auc"].mean().std(ddof=1)) if g["model"].nunique() > 1 else 0.0}
            for f, g in s.groupby("fraction")}
        for f, g in e.groupby("fraction"):
            print(f"  {init:8s} ensemble  {f * 100:3.0f}%  AUC {g['auc'].mean():.3f} ± {g['auc'].std(ddof=1):.3f}"
                  f"   (single members: {s[s['fraction'] == f]['auc'].mean():.3f})")
    save_json(out, os.path.join(OUT, "results.json"))
    print(f"Saved -> {OUT}  (paired statistics: scripts/22_fewshot_stats.py)")


if __name__ == "__main__":
    main()
