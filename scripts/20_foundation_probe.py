"""
20_foundation_probe.py -- would a retinal foundation model transfer better? (revision)

Frozen features from three encoders are compared with the same linear probe:
  retfound      RETFound (ViT-L/16, MAE pretraining on 1.6 M color fundus photographs),
                average-pooled patch tokens, 224 px input
  imagenet_r50  ImageNet-pretrained ResNet50 (the starting point of HYGD training), 384 px
  hygd_r50      HYGD-trained ResNet50 (seed 42, fold 0; the member used in step 07), 384 px
All images: crop to the fundus circle, 88% border mask, resize, ImageNet normalization.
No color matching, no test-time augmentation (the comparison is between encoders).

Experiments (linear probe = L2 logistic regression on standardized features; C chosen
by patient-grouped 5-fold CV on the training data, grid 1e-4..1e1):
  A  Probe trained on the HYGD development set (seed-42 split); evaluated on the HYGD
     test set (image and patient level) and, without any adaptation, on ORIGA and PAPILA.
  B  Few-shot on PAPILA: probe trained on the same calibration draws as step 07
     (49/85/122 patients x 5) and evaluated on the same fixed evaluation set (196 eyes).
     Paired Wilcoxon tests between encoders over the 15 draws.

Weights: RETFound is gated on Hugging Face. Once only:
  1. create a Hugging Face account and request access at
     https://huggingface.co/YukunZhou/RETFound_mae_natureCFP (approval is usually quick);
  2. create a token (https://huggingface.co/settings/tokens) and run
     huggingface-cli login --token YOUR_TOKEN
Alternatively download the .pth file by hand and set RETFOUND_WEIGHTS in config.py
(or pass --weights PATH).

Needs: steps 02 and 05 (seed-42 split; PAPILA/ORIGA lists), the images. GPU recommended
(about 10-20 min on a GTX 1050 Ti; features are cached, so re-runs take seconds).
Usage:
    python scripts/20_foundation_probe.py [--weights PATH]
Outputs: results/revision/foundation_probe/{features_*.npz, transfer.json, fewshot_runs.csv, fewshot.json}
"""
import os
import sys
import json
import argparse

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
import pandas as pd
import torch
import timm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.common import mask_border, load_ensemble_member
from hygd.external import crop_to_fundus_circle, build_papila_df, build_origa_df
from hygd.stats import cluster_bootstrap, save_json

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
OUT = os.path.join(config.RESULTS_DIR, "revision", "foundation_probe")


# ----------------------------------------------------------------------------- encoders
def find_retfound_weights(cli_path):
    if cli_path:
        return cli_path
    p = getattr(config, "RETFOUND_WEIGHTS", None)
    if p and os.path.exists(p):
        return p
    from huggingface_hub import hf_hub_download, list_repo_files
    repo = "YukunZhou/RETFound_mae_natureCFP"
    files = [f for f in list_repo_files(repo) if f.endswith((".pth", ".pt", ".bin"))]
    assert files, f"no weight file found in {repo}"
    return hf_hub_download(repo, files[0])


def build_retfound(weights, device):
    # RETFound's own fine-tuning code uses global average pooling of patch tokens with a
    # freshly initialized fc_norm; timm's ViT with global_pool="avg" is the same layout.
    model = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0, global_pool="avg")
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    sd = {k: v for k, v in sd.items() if not k.startswith(("decoder", "mask_token", "head"))}
    msg = model.load_state_dict(sd, strict=False)
    missing = [k for k in msg.missing_keys if not k.startswith("fc_norm")]
    assert not missing, f"RETFound weights did not load: missing {missing[:5]}"
    print(f"RETFound loaded from {weights} (ignored keys: {len(msg.unexpected_keys)})")
    del ck, sd
    if device == "cuda":                     # ViT-L in half precision (~0.6 GB) fits a 4 GB GPU
        model = model.half()
        torch.cuda.empty_cache()
    return model.to(device).eval(), 224


def build_imagenet_r50(device):
    return timm.create_model("resnet50", pretrained=True, num_classes=0).to(device).eval(), config.TRAIN["img_size"]


def build_hygd_r50(device):
    run_dir = os.path.join(config.RUNS[config.REFERENCE_SEED], "checkpoints", "resnet50_fold0")
    model, _, _, _ = load_ensemble_member(run_dir, config.TRAIN["dropout"], device)
    return model[0].eval(), config.TRAIN["img_size"]           # backbone only (pooled 2048-d features)


# ----------------------------------------------------------------------------- data
def datasets():
    hy = pd.read_csv(os.path.join(config.RUNS[config.REFERENCE_SEED], "labels_with_splits.csv"))
    hy = pd.DataFrame({"path": [os.path.join(config.HYGD_IMAGES_DIR, n) for n in hy["Image Name"]],
                       "name": hy["Image Name"], "patient": hy["Patient"],
                       "label": (hy["Label"] == "GON+").astype(int), "split": hy["split"]})
    pp = build_papila_df(config.PAPILA_ROOT)
    pp = pd.DataFrame({"path": [os.path.join(config.PAPILA_ROOT, "FundusImages", n) for n in pp["Image Name"]],
                       "name": pp["Image Name"], "patient": pp["Patient"].astype(int),
                       "label": (pp["Label"] == "GON+").astype(int)})
    og = build_origa_df(config.ORIGA_LABELS_CSV, config.ORIGA_IMAGES_DIR)
    og = pd.DataFrame({"path": og["image_path"], "name": og["Filename"],
                       "patient": np.arange(len(og)), "label": og["label"].astype(int)})
    return {"hygd": hy, "papila": pp, "origa": og}


def load_image(path, size):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    img = mask_border(crop_to_fundus_circle(img), config.TRAIN["border_shrink_ratio"])
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return ((img - MEAN) / STD).transpose(2, 0, 1)


@torch.no_grad()
def extract(model, size, paths, device, bs=4):
    feats = []
    dtype = next(model.parameters()).dtype
    for i in range(0, len(paths), bs):
        x = torch.from_numpy(np.stack([load_image(p, size) for p in paths[i:i + bs]])).to(device, dtype=dtype)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda" and dtype == torch.float32)):
            f = model(x)
        feats.append(f.float().cpu().numpy())
        if (i // bs) % 25 == 0:
            print(f"    {i + len(x)}/{len(paths)}")
    return np.concatenate(feats)


# ----------------------------------------------------------------------------- probe
def fit_probe(X, y, groups, seed=0):
    n_splits = int(min(5, len(np.unique(groups[y == 1])), len(np.unique(groups[y == 0]))))
    best_c, best = C_GRID[2], -1
    if n_splits >= 2:
        for c in C_GRID:
            oof = np.zeros(len(y))
            for tr, te in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, y, groups):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)).fit(X[tr], y[tr])
                oof[te] = m.predict_proba(X[te])[:, 1]
            a = roc_auc_score(y, oof)
            if a > best:
                best, best_c = a, c
    m = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=5000)).fit(X, y)
    return m, best_c


def auc_ci(df, prob, nb, bs):
    d = pd.DataFrame({"patient": df["patient"].values, "label": df["label"].values, "prob": prob})
    return float(roc_auc_score(d["label"], d["prob"])), cluster_bootstrap(d, 0.5, nb, bs)["auc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="path to RETFound .pth (otherwise downloaded from Hugging Face)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")
    D = datasets()
    for k, d in D.items():
        print(f"{k}: {len(d)} images")

    encoders = {"retfound": lambda: build_retfound(find_retfound_weights(args.weights), device),
                "imagenet_r50": lambda: build_imagenet_r50(device),
                "hygd_r50": lambda: build_hygd_r50(device)}
    F = {}
    for enc, builder in encoders.items():
        cache = os.path.join(OUT, f"features_{enc}.npz")
        if os.path.exists(cache):
            z = np.load(cache, allow_pickle=True)
            F[enc] = {k: z[k] for k in D}
            print(f"{enc}: features loaded from cache")
            continue
        model, size = builder()
        F[enc] = {}
        for k, d in D.items():
            print(f"  {enc} / {k}: extracting")
            F[enc][k] = extract(model, size, list(d["path"]), device)
        np.savez(cache, **F[enc])
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    nb, bs = config.EVAL["n_bootstrap"], config.EVAL["bootstrap_seed"]
    hy = D["hygd"]
    dev, test = (hy["split"] == "dev").values, (hy["split"] == "test").values

    # A. HYGD-trained probe: internal test and transfer without adaptation
    transfer = {}
    print("\nA. Probe trained on HYGD development set (seed-42 split)")
    for enc in encoders:
        X = F[enc]["hygd"]
        m, c = fit_probe(X[dev], hy["label"].values[dev], hy["patient"].values[dev])
        r = {"C": c}
        p_test = m.predict_proba(X[test])[:, 1]
        r["hygd_test_image_auc"], r["hygd_test_image_ci"] = auc_ci(hy[test], p_test, nb, bs)
        tp = hy[test].assign(prob=p_test).groupby("patient", as_index=False).agg(label=("label", "first"), prob=("prob", "mean"))
        r["hygd_test_patient_auc"] = float(roc_auc_score(tp["label"], tp["prob"]))
        for ext in ["origa", "papila"]:
            r[f"{ext}_auc"], r[f"{ext}_ci"] = auc_ci(D[ext], m.predict_proba(F[enc][ext])[:, 1], nb, bs)
        transfer[enc] = r
        print(f"  {enc:13s} HYGD test AUC {r['hygd_test_image_auc']:.3f} (patient {r['hygd_test_patient_auc']:.3f}) | "
              f"ORIGA {r['origa_auc']:.3f} ({r['origa_ci'][0]:.3f}-{r['origa_ci'][1]:.3f}) | "
              f"PAPILA {r['papila_auc']:.3f} ({r['papila_ci'][0]:.3f}-{r['papila_ci'][1]:.3f})")
    save_json(transfer, os.path.join(OUT, "transfer.json"))

    # B. few-shot linear probe on PAPILA, same draws as step 07
    cfg = config.ADAPTATION
    pp = D["papila"]
    pat = pp.groupby("patient")["label"].max().reset_index()
    pool, evp = train_test_split(pat, test_size=cfg["eval_fraction"], stratify=pat["label"], random_state=cfg["seed"])
    ev_m = pp["patient"].isin(evp["patient"]).values
    rows = []
    print(f"\nB. Few-shot linear probe on PAPILA (eval set {ev_m.sum()} eyes)")
    for frac in cfg["calib_fractions"]:
        n_cal = int(round(frac * len(pat)))
        for r in range(cfg["n_repeats"]):
            seed = cfg["seed"] + 1000 * r + int(frac * 100)
            cal_pat = pool if n_cal >= len(pool) else train_test_split(pool, train_size=n_cal, stratify=pool["label"],
                                                                      random_state=seed)[0]
            cal_m = pp["patient"].isin(cal_pat["patient"]).values
            for enc in encoders:
                X = F[enc]["papila"]
                m, c = fit_probe(X[cal_m], pp["label"].values[cal_m], pp["patient"].values[cal_m], seed=seed)
                auc = roc_auc_score(pp["label"].values[ev_m], m.predict_proba(X[ev_m])[:, 1])
                rows.append({"fraction": frac, "repeat": r, "n_cal_patients": len(cal_pat), "encoder": enc,
                             "C": c, "auc": auc})
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT, "fewshot_runs.csv"), index=False)
    summ = runs.groupby(["encoder", "fraction"])["auc"].agg(["mean", "std"]).reset_index()
    for _, s in summ.iterrows():
        print(f"  {s['encoder']:13s} {s['fraction'] * 100:3.0f}%  AUC {s['mean']:.3f} ± {s['std']:.3f}")
    piv = runs.pivot_table(index=["fraction", "repeat"], columns="encoder", values="auc")
    paired = {}
    for a, b in [("retfound", "imagenet_r50"), ("retfound", "hygd_r50"), ("hygd_r50", "imagenet_r50")]:
        d = piv[a] - piv[b]
        paired[f"{a}_minus_{b}"] = {"mean_delta_auc": float(d.mean()), "n_higher": int((d > 0).sum()), "n": int(len(d)),
                                    "wilcoxon_p": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0}
        print(f"  {a} - {b}: mean dAUC {d.mean():+.3f}, higher in {(d > 0).sum()}/{len(d)}, "
              f"p={paired[f'{a}_minus_{b}']['wilcoxon_p']:.4f}")
    save_json({"summary": summ.to_dict("records"), "paired": paired}, os.path.join(OUT, "fewshot.json"))
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
