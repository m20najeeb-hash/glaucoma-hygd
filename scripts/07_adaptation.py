"""
07_adaptation.py -- Tables 6-7 and Fig. 2: label-free (AdaBN) and few-shot adaptation.

(Identical to external_adaptation_phase1.py except that paths come from config.py.)

Design rule: every design choice is made on PAPILA; ORIGA only receives the
label-free method (AdaBN), unchanged, as a clean test.

PART 1  Zero-label BatchNorm adaptation (AdaBN), full 10-model ensemble
        - zero-shot vs AdaBN on PAPILA and ORIGA (transductive: BN statistics
          re-estimated on the unlabelled target images; no labels, no training)
        - AUC, paired DeLong test, Brier, ECE, sensitivity/specificity at the
          HYGD threshold (0.4341)

PART 2  Repeated few-shot adaptation on PAPILA with a FIXED evaluation set
        - fixed 40% of PAPILA patients held out for evaluation (never used for
          adaptation); calibration sets of 20/35/50% of all patients drawn
          N_REPEATS times from the remaining 60%
        - modes (single member, resnet50_fold0, as in the paper):
            zero_shot          no change
            bn_only            AdaBN on the calibration images (labels unused)
            head_only          train the classification head, BN frozen
            block_head_bnfrozen  train last block + head, BN frozen
            block_head_bntrain   train last block + head, BN in train mode
                                 (= the initial few-shot configuration)
        - threshold re-selection: for zero_shot and bn_only (no labels used in
          adaptation), the threshold is re-chosen on the calibration set
          (target sensitivity 95%, and Youden J) and applied to the eval set

Patient label for PAPILA = GON+ if either eye is GON+ (stratification only;
all metrics are per eye, as in the paper).

Usage:
    python scripts/07_adaptation.py
Outputs: results/adaptation/   Time: ~1-1.5 h on a GTX 1050 Ti.
"""

import os
import sys
import copy
import glob
import json
import math
import random
import traceback

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, confusion_matrix, matthews_corrcoef


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as _C

CONFIG = {
    "run_parts": [1, 2],
    "papila_root": _C.PAPILA_ROOT,
    "origa_labels_csv": _C.ORIGA_LABELS_CSV,
    "origa_images_dir": _C.ORIGA_IMAGES_DIR,
    "hygd_images_dir": _C.HYGD_IMAGES_DIR,
    "run_dir": _C.checkpoints_dir(_C.REFERENCE_SEED),
    "out_dir": os.path.join(_C.RESULTS_DIR, "adaptation"),
    "border_shrink_ratio": _C.TRAIN["border_shrink_ratio"],
    "dropout": _C.TRAIN["dropout"],
    "use_tta": True,
    "n_color_reference_samples": _C.EVAL["n_color_reference_samples"],
    "threshold_hygd": 0.4341,
    "batch_size": 16,
    "source_run": _C.ADAPTATION["source_run"],
    "eval_fraction": _C.ADAPTATION["eval_fraction"],
    "calib_fractions": _C.ADAPTATION["calib_fractions"],
    "n_repeats": _C.ADAPTATION["n_repeats"],
    "modes": _C.ADAPTATION["modes"],
    "ft_epochs": _C.ADAPTATION["ft_epochs"],
    "ft_lr": _C.ADAPTATION["ft_lr"],
    "ft_lr_head_only": _C.ADAPTATION["ft_lr_head_only"],
    "ft_weight_decay": _C.ADAPTATION["ft_weight_decay"],
    "ft_batch_size": _C.ADAPTATION["ft_batch_size"],
    "target_sensitivity": 0.95,
    "ece_bins": _C.EVAL["ece_bins"],
    "seed": _C.ADAPTATION["seed"],
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PAPILA_COLUMNS = ["ID", "Age", "Gender", "Diagnosis", "dioptre_1", "dioptre_2", "astigmatism",
                  "Phakic_Pseudophakic", "IOP_Pneumatic", "IOP_Perkins", "Pachymetry",
                  "Axial_Length", "VF_MD"]
SUMMARY = []


def log(msg=""):
    print(msg)
    SUMMARY.append(str(msg))


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------
def load_papila_eye_labels(xlsx_path, eye_suffix):
    raw = pd.read_excel(xlsx_path, header=None, skiprows=3)
    raw = raw.iloc[:, :len(PAPILA_COLUMNS)]
    raw.columns = PAPILA_COLUMNS
    raw = raw.dropna(subset=["ID"]).copy()
    raw["patient_num"] = raw["ID"].astype(str).str.extract(r"(\d+)").astype(int)
    raw["image_name"] = raw["patient_num"].apply(lambda n: f"RET{n:03d}{eye_suffix}.jpg")
    raw["Diagnosis"] = pd.to_numeric(raw["Diagnosis"], errors="coerce")
    raw["label"] = raw["Diagnosis"].map(lambda d: 1 if d in (1, 2) else 0)
    raw["patient"] = raw["patient_num"]
    return raw[["image_name", "patient", "label"]]


def build_papila_df(root):
    od = load_papila_eye_labels(os.path.join(root, "ClinicalData", "patient_data_od.xlsx"), "OD")
    os_ = load_papila_eye_labels(os.path.join(root, "ClinicalData", "patient_data_os.xlsx"), "OS")
    df = pd.concat([od, os_], ignore_index=True)
    img_dir = os.path.join(root, "FundusImages")
    df["path"] = df["image_name"].apply(lambda n: os.path.join(img_dir, n))
    df = df[df["path"].apply(os.path.exists)].reset_index(drop=True)
    return df


def build_origa_df(labels_csv, images_dir):
    d = pd.read_csv(labels_csv)
    df = pd.DataFrame({"image_name": d["Filename"], "label": d["Glaucoma"].astype(int)})
    df["patient"] = np.arange(len(df))          # no patient IDs in this release
    df["path"] = df["image_name"].apply(lambda n: os.path.join(images_dir, n))
    df = df[df["path"].apply(os.path.exists)].reset_index(drop=True)
    return df


def crop_to_fundus_circle(image, pad_frac=0.02):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    side = int(max(w, h) * (1 + pad_frac))
    cx, cy = x + w // 2, y + h // 2
    x0, y0 = max(cx - side // 2, 0), max(cy - side // 2, 0)
    x1, y1 = min(x0 + side, image.shape[1]), min(y0 + side, image.shape[0])
    cropped = image[y0:y1, x0:x1]
    return cropped if cropped.size else image


def mask_border(image, shrink):
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (w // 2, h // 2), int(min(h, w) / 2 * shrink), 255, -1)
    out = image.copy()
    out[mask == 0] = 0
    return out


def foreground_mask(image, thresh=10):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) > thresh


def compute_reference_color_stats(images_dir, n_samples, seed=42):
    files = [f for f in os.listdir(images_dir) if f.lower().endswith(".jpg")]
    random.seed(seed)
    sample = random.sample(files, min(n_samples, len(files)))
    means, stds, count = np.zeros(3), np.zeros(3), 0
    for fname in sample:
        img = cv2.imread(os.path.join(images_dir, fname))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        m = foreground_mask(img.astype(np.uint8))
        if m.sum() == 0:
            continue
        for c in range(3):
            ch = img[..., c][m]
            means[c] += ch.mean(); stds[c] += ch.std()
        count += 1
    return means / count, stds / count


def match_color_stats(image, ref_mean, ref_std):
    img = image.astype(np.float32)
    m = foreground_mask(image)
    if m.sum() == 0:
        return image
    for c in range(3):
        ch = img[..., c]
        fg = ch[m]
        ch[m] = (fg - fg.mean()) / (fg.std() + 1e-6) * ref_std[c] + ref_mean[c]
        img[..., c] = ch
    return np.clip(img, 0, 255).astype(np.uint8)


def preprocess_cache(df, img_size, cfg, ref_mean, ref_std, tag):
    """Crop -> colour-match -> border-mask -> resize ONCE (identical to the
    validated pipeline, whose transforms start with the same resize)."""
    resize = A.Compose([A.LongestMaxSize(max_size=img_size),
                        A.PadIfNeeded(min_height=img_size, min_width=img_size,
                                      border_mode=cv2.BORDER_CONSTANT, fill=0)])
    cache = []
    for i, p in enumerate(df["path"]):
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        img = crop_to_fundus_circle(img)
        img = match_color_stats(img, ref_mean, ref_std)
        img = mask_border(img, cfg["border_shrink_ratio"])
        cache.append(resize(image=img)["image"])
        if (i + 1) % 100 == 0:
            print(f"  [{tag}] preprocessed {i + 1}/{len(df)}")
    return cache


def train_tf():
    hole = 384 // 16
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        A.CoarseDropout(num_holes_range=(1, 3), hole_height_range=(hole, hole),
                        hole_width_range=(hole, hole), fill=0, p=0.15),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])


def eval_tf():
    return A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])


class CachedDS(Dataset):
    def __init__(self, images, labels, tf):
        self.images, self.labels, self.tf = images, list(labels), tf

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.tf(image=self.images[i])["image"], torch.tensor(self.labels[i], dtype=torch.float32)


# ---------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------
def build_model(backbone, dropout):
    net = timm.create_model(backbone, pretrained=False, num_classes=0)
    return nn.Sequential(net, nn.Sequential(nn.Dropout(dropout), nn.Linear(net.num_features, 1)))


def load_member(run_dir, cfg, device):
    ckpt = torch.load(os.path.join(run_dir, "best_model.pt"), map_location=device)
    backbone = ckpt.get("backbone", os.path.basename(run_dir).rsplit("_fold", 1)[0])
    model = build_model(backbone, cfg["dropout"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, backbone, ckpt["img_size"]


def is_bn(m):
    return isinstance(m, nn.modules.batchnorm._BatchNorm)


def set_bn_eval(model):
    for m in model.modules():
        if is_bn(m):
            m.eval()


@torch.no_grad()
def adabn(model, loader, device):
    """Re-estimate BN running statistics on unlabelled images (cumulative average)."""
    model.eval()
    for m in model.modules():
        if is_bn(m):
            m.reset_running_stats()
            m.momentum = None
            m.train()
    for x, _ in loader:
        x = x.to(device)
        model(x)
        model(torch.flip(x, dims=[-1]))   # flipped views too, matching TTA at inference
    model.eval()
    return model


@torch.no_grad()
def predict(model, loader, device, tta):
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device)
        p = torch.sigmoid(model(x).squeeze(1))
        if tta:
            p = (p + torch.sigmoid(model(torch.flip(x, dims=[-1])).squeeze(1))) / 2
        out.extend(p.cpu().numpy().tolist())
    return np.array(out)


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------
def brier_ece(y, p, n_bins):
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
              for b in range(n_bins) if (idx == b).any())
    return float(np.mean((p - y) ** 2)), float(ece)


def metrics(y, p, thr, n_bins):
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    brier, ece = brier_ece(y, p, n_bins)
    return {"auc": float(roc_auc_score(y, p)), "sens": float(sens), "spec": float(spec),
            "bal_acc": float((sens + spec) / 2), "mcc": float(matthews_corrcoef(y, pred)),
            "brier": brier, "ece": ece, "thr": float(thr)}


def threshold_for_sensitivity(y, p, target):
    y = np.asarray(y).astype(int)
    for t in np.unique(p)[::-1]:
        pred = p >= t
        if pred[y == 1].mean() >= target:
            return float(t)
    return float(np.min(p))


def threshold_youden(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def _midrank(x):
    order = np.argsort(x); xs = x[order]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n); out[order] = t
    return out


def delong(y, p1, p2):
    y = np.asarray(y).astype(int)
    P = np.vstack([p1, p2]).astype(float)
    pos, neg = P[:, y == 1], P[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos]); ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n; v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    p = 1.0 if var <= 0 else float(2 * stats.norm.sf(abs(aucs[0] - aucs[1]) / math.sqrt(var)))
    return float(aucs[0]), float(aucs[1]), p


def fmt(m):
    return (f"AUC {m['auc']:.4f} | sens {m['sens']:.3f} spec {m['spec']:.3f} "
            f"balAcc {m['bal_acc']:.3f} MCC {m['mcc']:+.3f} | Brier {m['brier']:.3f} ECE {m['ece']:.3f}")


# ---------------------------------------------------------------------
# PART 1
# ---------------------------------------------------------------------
def part1(cfg, device, datasets):
    log("\n" + "=" * 72 + "\nPART 1: Zero-label BatchNorm adaptation (AdaBN), full 10-model ensemble\n" + "=" * 72)
    run_dirs = sorted(glob.glob(os.path.join(cfg["run_dir"], "*_fold*")))
    results = {}
    for name, (df, cache) in datasets.items():
        loader = DataLoader(CachedDS(cache, df["label"], eval_tf()), batch_size=cfg["batch_size"], shuffle=False)
        p0, p1 = [], []
        for rd in run_dirs:
            model, _, _ = load_member(rd, cfg, device)
            p0.append(predict(model, loader, device, cfg["use_tta"]))
            adabn(model, loader, device)
            p1.append(predict(model, loader, device, cfg["use_tta"]))
        p0, p1 = np.mean(p0, axis=0), np.mean(p1, axis=0)
        y = df["label"].values
        m0 = metrics(y, p0, cfg["threshold_hygd"], cfg["ece_bins"])
        m1 = metrics(y, p1, cfg["threshold_hygd"], cfg["ece_bins"])
        _, _, p_dl = delong(y, p0, p1)
        log(f"\n{name} (N={len(y)}, GON+ {int(y.sum())}):")
        log(f"  zero-shot : {fmt(m0)}")
        log(f"  AdaBN     : {fmt(m1)}")
        log(f"  DeLong p (zero-shot vs AdaBN) = {p_dl:.4f}")
        log(f"  sanity: zero-shot AUC should be ~{'0.571' if name == 'PAPILA' else '0.564'}")
        pd.DataFrame({"image_name": df["image_name"], "label": y, "prob_zero_shot": p0,
                      "prob_adabn": p1}).to_csv(os.path.join(cfg["out_dir"], f"part1_{name}_predictions.csv"), index=False)
        results[name] = {"zero_shot": m0, "adabn": m1, "delong_p": p_dl, "n": int(len(y))}
    return results


# ---------------------------------------------------------------------
# PART 2
# ---------------------------------------------------------------------
def configure_trainable(model, backbone, mode):
    net = model[0]
    for p in model.parameters():
        p.requires_grad = False
    if mode in ("block_head_bnfrozen", "block_head_bntrain"):
        block = net.layer4 if backbone.startswith("resnet") else net.blocks[-2:]
        for p in block.parameters():
            p.requires_grad = True
    for p in model[1].parameters():
        p.requires_grad = True


def finetune(model, backbone, mode, cal_imgs, cal_y, cfg, device):
    configure_trainable(model, backbone, mode)
    loader = DataLoader(CachedDS(cal_imgs, cal_y, train_tf()), batch_size=cfg["ft_batch_size"], shuffle=True)
    n_pos = int(np.sum(cal_y)); n_neg = len(cal_y) - n_pos
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1), device=device, dtype=torch.float32))
    lr = cfg["ft_lr_head_only"] if mode == "head_only" else cfg["ft_lr"]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                            weight_decay=cfg["ft_weight_decay"])
    for _ in range(cfg["ft_epochs"]):
        model.train()
        if mode != "block_head_bntrain":
            set_bn_eval(model)              # keep source BN statistics fixed
        for x, yb in loader:
            opt.zero_grad()
            loss = crit(model(x.to(device)).squeeze(1), yb.to(device))
            loss.backward()
            opt.step()
    model.eval()
    return model


def part2(cfg, device, df, cache):
    log("\n" + "=" * 72 + "\nPART 2: Repeated few-shot adaptation on PAPILA, fixed evaluation set\n" + "=" * 72)
    pat = df.groupby("patient")["label"].max().reset_index()
    pool, ev = train_test_split(pat, test_size=cfg["eval_fraction"], stratify=pat["label"], random_state=cfg["seed"])
    ev_idx = df.index[df["patient"].isin(ev["patient"])].tolist()
    ev_y = df.loc[ev_idx, "label"].values
    ev_loader = DataLoader(CachedDS([cache[i] for i in ev_idx], ev_y, eval_tf()),
                           batch_size=cfg["batch_size"], shuffle=False)
    log(f"Fixed eval set: {len(ev)} patients, {len(ev_idx)} eyes (GON+ eyes {int(ev_y.sum())}); "
        f"pool: {len(pool)} patients")

    src_dir = os.path.join(cfg["run_dir"], cfg["source_run"])
    base, backbone, _ = load_member(src_dir, cfg, device)
    p_zero = predict(base, ev_loader, device, cfg["use_tta"])
    m_zero = metrics(ev_y, p_zero, cfg["threshold_hygd"], cfg["ece_bins"])
    log(f"Zero-shot on fixed eval set ({cfg['source_run']}): {fmt(m_zero)}")
    trans = adabn(copy.deepcopy(base), ev_loader, device)
    m_trans = metrics(ev_y, predict(trans, ev_loader, device, cfg["use_tta"]), cfg["threshold_hygd"], cfg["ece_bins"])
    log(f"AdaBN on the (unlabelled) eval set itself:      {fmt(m_trans)}")

    rows = []
    n_total = len(pat)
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
            cal_eval_loader = DataLoader(CachedDS(cal_imgs, cal_y, eval_tf()), batch_size=cfg["batch_size"], shuffle=False)
            for mode in cfg["modes"]:
                set_seed(seed)
                try:
                    model = copy.deepcopy(base)
                    if mode == "bn_only":
                        adabn(model, cal_eval_loader, device)
                    elif mode != "zero_shot":
                        finetune(model, backbone, mode, cal_imgs, cal_y, cfg, device)
                    p_ev = predict(model, ev_loader, device, cfg["use_tta"])
                    row = {"fraction": frac, "repeat": r, "mode": mode, "n_cal_patients": len(cal_pat),
                           "n_cal_eyes": len(cal_idx), **{f"{k}": v for k, v in
                           metrics(ev_y, p_ev, cfg["threshold_hygd"], cfg["ece_bins"]).items()}}
                    if mode in ("zero_shot", "bn_only"):
                        p_cal = predict(model, cal_eval_loader, device, cfg["use_tta"])
                        for tag, t in [("sens95", threshold_for_sensitivity(cal_y, p_cal, cfg["target_sensitivity"])),
                                       ("youden", threshold_youden(cal_y, p_cal))]:
                            mt = metrics(ev_y, p_ev, t, cfg["ece_bins"])
                            row.update({f"{tag}_thr": t, f"{tag}_sens": mt["sens"], f"{tag}_spec": mt["spec"],
                                        f"{tag}_bal_acc": mt["bal_acc"], f"{tag}_mcc": mt["mcc"]})
                    rows.append(row)
                    print(f"  frac {frac:.2f} rep {r} {mode:20s} AUC {row['auc']:.4f}")
                except Exception as e:
                    log(f"  FAILED frac {frac} rep {r} mode {mode}: {e}")
                    log(traceback.format_exc())
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(cfg["out_dir"], "part2_all_runs.csv"), index=False)

    log("\nMean ± SD over repeats (fixed eval set; metrics per eye):")
    log(f"{'fraction':>8} {'mode':22s} {'AUC':>15} {'bal.acc@0.4341':>16} {'spec@0.4341':>13} {'ECE':>13}")
    summ = []
    for (frac, mode), g in res.groupby(["fraction", "mode"], sort=False):
        s = {"fraction": frac, "mode": mode, "n": len(g)}
        for k in ["auc", "bal_acc", "spec", "ece", "brier"]:
            s[f"{k}_mean"], s[f"{k}_sd"] = g[k].mean(), g[k].std(ddof=1)
        summ.append(s)
        log(f"{frac*100:>7.0f}% {mode:22s} {s['auc_mean']:.3f} ± {s['auc_sd']:.3f}   "
            f"{s['bal_acc_mean']:.3f} ± {s['bal_acc_sd']:.3f}  {s['spec_mean']:.3f} ± {s['spec_sd']:.3f}  "
            f"{s['ece_mean']:.3f} ± {s['ece_sd']:.3f}")
    pd.DataFrame(summ).to_csv(os.path.join(cfg["out_dir"], "part2_summary.csv"), index=False)

    log("\nThreshold re-selection on the calibration set (zero_shot / bn_only; mean ± SD):")
    for (frac, mode), g in res[res["mode"].isin(["zero_shot", "bn_only"])].groupby(["fraction", "mode"], sort=False):
        log(f"{frac*100:>7.0f}% {mode:10s} sens95-thr: sens {g['sens95_sens'].mean():.3f} spec {g['sens95_spec'].mean():.3f} "
            f"balAcc {g['sens95_bal_acc'].mean():.3f} ± {g['sens95_bal_acc'].std(ddof=1):.3f} | "
            f"Youden-thr: sens {g['youden_sens'].mean():.3f} spec {g['youden_spec'].mean():.3f} "
            f"balAcc {g['youden_bal_acc'].mean():.3f} ± {g['youden_bal_acc'].std(ddof=1):.3f}")

    # paired comparison of modes vs block_head_bntrain (same draws): Wilcoxon over all fraction x repeat
    log("\nPaired comparison of AUC against block_head_bntrain (same calibration draws; Wilcoxon signed-rank):")
    piv = res.pivot_table(index=["fraction", "repeat"], columns="mode", values="auc")
    for mode in cfg["modes"]:
        if mode == "block_head_bntrain" or mode not in piv:
            continue
        d = (piv[mode] - piv["block_head_bntrain"]).dropna()
        try:
            p = stats.wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else 1.0
        except ValueError:
            p = float("nan")
        log(f"  {mode:22s} mean ΔAUC {d.mean():+.4f} (n={len(d)}), p={p:.4f}")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for mode in cfg["modes"]:
        g = res[res["mode"] == mode].groupby("fraction")["auc"]
        ax.errorbar(g.mean().index * 100, g.mean().values, yerr=g.std(ddof=1).values, marker="o", capsize=3, label=mode)
    ax.axhline(m_trans["auc"], ls=":", color="gray", label="AdaBN on eval set (unlabelled)")
    ax.set_xlabel("Calibration set (% of PAPILA patients)"); ax.set_ylabel("AUC on fixed evaluation set")
    ax.set_title("PAPILA adaptation (mean ± SD over repeats)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(cfg["out_dir"], "part2_auc_vs_fraction.png"), dpi=150); plt.close(fig)
    return {"zero_shot_fixed_eval": m_zero, "adabn_on_eval": m_trans, "summary": summ}


# ---------------------------------------------------------------------
def main():
    cfg = CONFIG
    os.makedirs(cfg["out_dir"], exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device={device}")
    ref_mean, ref_std = compute_reference_color_stats(cfg["hygd_images_dir"], cfg["n_color_reference_samples"])

    first = sorted(glob.glob(os.path.join(cfg["run_dir"], "*_fold*")))[0]
    img_size = torch.load(os.path.join(first, "best_model.pt"), map_location="cpu")["img_size"]

    papila = build_papila_df(cfg["papila_root"])
    log(f"PAPILA: {len(papila)} eyes, {papila['patient'].nunique()} patients, GON+ eyes {int(papila['label'].sum())}")
    papila_cache = preprocess_cache(papila, img_size, cfg, ref_mean, ref_std, "PAPILA")
    datasets = {"PAPILA": (papila, papila_cache)}

    results = {}
    if 1 in cfg["run_parts"]:
        origa = build_origa_df(cfg["origa_labels_csv"], cfg["origa_images_dir"])
        log(f"ORIGA: {len(origa)} images, glaucoma {int(origa['label'].sum())}")
        datasets["ORIGA"] = (origa, preprocess_cache(origa, img_size, cfg, ref_mean, ref_std, "ORIGA"))
        try:
            results["part1"] = part1(cfg, device, datasets)
        except Exception as e:
            log(f"PART 1 FAILED: {e}"); log(traceback.format_exc())
    if 2 in cfg["run_parts"]:
        try:
            results["part2"] = part2(cfg, device, papila, papila_cache)
        except Exception as e:
            log(f"PART 2 FAILED: {e}"); log(traceback.format_exc())

    with open(os.path.join(cfg["out_dir"], "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    with open(os.path.join(cfg["out_dir"], "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(SUMMARY))
    print(f"\nDone -> {cfg['out_dir']}")


if __name__ == "__main__":
    main()
