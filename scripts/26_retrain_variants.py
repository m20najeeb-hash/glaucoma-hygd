"""
26_retrain_variants.py -- does the transfer failure depend on resolution, on the image
region the network sees, or on acquisition-confounded training data? (revision 2)

Three controlled retraining experiments, each a 5-fold ResNet50 ensemble on the seed-42
split, compared with the existing seed-42 ResNet50 members ("baseline", no retraining):

  res512     identical training, input 512 px instead of 384 px (HYGD originals are
             about 1,900 px wide; does down-sampling erase optic-disc detail?)
  disc_crop  the network sees only a square around the optic disc (side = 0.30 x the
             field-of-view diameter, about twice the disc diameter), resized to 384 px.
             This removes most of the field of view, the vessel arcades, the image
             border and the camera-specific periphery, i.e. most acquisition cues.
             The disc is located by a fixed, label-free rule (compact bright blob where the
             large vessels converge, away from the field-of-view edge); its accuracy is
             checked against the expert disc masks of ORIGA and the expert disc contours of
             PAPILA, and visually on 64 random HYGD images.
  matched    trained only on an acquisition-matched subset of the development set:
             a propensity model of the label from the 9 acquisition features of step 16
             (patient-grouped out-of-fold) is cut into deciles, and within each decile
             the majority class is randomly down-sampled to the minority count, so that
             acquisition features no longer predict the label in the training data.

Every variant uses the paper's training recipe (config.TRAIN: focal loss, Mixup, AdamW
lr 1e-4, up to 40 epochs, patience 8, flip TTA; effective batch 16 -- for 512 px two
batches of 8 are accumulated). The decision threshold is chosen on the out-of-fold
development predictions (95% sensitivity), as in the paper.

Evaluation for every variant (and the baseline): HYGD test set (image and patient level),
an acquisition-matched subset of the HYGD test set (same propensity strata, fitted on the
development set), ORIGA and PAPILA without adaptation. Paired DeLong tests against the
baseline on the same images.

Resumable: trained folds are skipped. Checkpoints go to runs/variants/<variant>/.
Usage:
    python scripts/26_retrain_variants.py                              # all variants
    python scripts/26_retrain_variants.py --variants disc_crop matched
    python scripts/26_retrain_variants.py --check-disc-only            # localisation check + preview, no training
Time on a GTX 1050 Ti: disc_crop about 2.5 h, matched about 1.5 h, res512 about 4-5 h.
Outputs: results/revision/variants/{disc_localisation.json, disc_crops_preview.jpg,
         matched_subset.json, <variant>_predictions.csv, variants.json}
"""
import os
import sys
import glob
import json
import argparse

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config
from hygd.common import (set_seed, mask_border, get_train_transforms, get_eval_transforms, build_model,
                         FocalLoss, mixup_batch, find_threshold_for_sensitivity, load_ensemble_member, LABEL_MAP)
from hygd.external import (build_papila_df, build_origa_df, compute_reference_color_stats, match_color_stats)
from hygd.stats import binary_metrics, cluster_bootstrap, delong_test, save_json

OUT = os.path.join(config.RESULTS_DIR, "revision", "variants")
RUNS_OUT = os.path.join(os.path.dirname(config.RUNS[config.REFERENCE_SEED]), "variants")
VARIANTS = {"res512": {"img_size": 512, "region": "full", "subset": "all", "batch": 8, "accum": 2},
            "disc_crop": {"img_size": 384, "region": "disc", "subset": "all", "batch": 16, "accum": 1},
            "matched": {"img_size": 384, "region": "full", "subset": "matched", "batch": 16, "accum": 1}}
BASELINE = {"img_size": 384, "region": "full", "subset": "all"}
DISC_SIDE = 0.30            # crop side as a fraction of the field-of-view diameter
ACQ = ["width", "file_kb", "quality", "mean_r", "mean_g", "mean_b", "sd_g", "sharpness", "fov_fill"]


# ----------------------------------------------------------------------------- geometry
def fundus_box(image):
    """Bounding square of the fundus (same rule as hygd.external.crop_to_fundus_circle), with offset."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, th = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return image, 0, 0
    x, y, w, h = cv2.boundingRect(max(cs, key=cv2.contourArea))
    side = int(max(w, h) * 1.02)
    cx, cy = x + w // 2, y + h // 2
    x0, y0 = max(cx - side // 2, 0), max(cy - side // 2, 0)
    x1, y1 = min(x0 + side, image.shape[1]), min(y0 + side, image.shape[0])
    crop = image[y0:y1, x0:x1]
    return (crop, x0, y0) if crop.size else (image, 0, 0)


def _z(x, m):
    v = x[m > 0]
    return (x - v.mean()) / (v.std() + 1e-6)


def locate_disc(fundus, return_maps=False):
    """Label-free optic-disc centre on the fundus-cropped RGB image; returns (cx, cy) in its
    pixel coordinates. Score = compact bright blob (local mean minus surround mean of the
    lightness channel) + vessel density (black-hat of the green channel), searched only at
    least 8% of the field-of-view diameter away from its edge. The blob term ignores broad
    illumination such as the bright crescents at the rim; the vessel term favours the place
    where the large vessels converge."""
    h, w = fundus.shape[:2]
    s = 512 / max(h, w)
    small = cv2.resize(fundus, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    fov = (gray > 15).astype(np.uint8)
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(fov)
    if n > 1:
        fov = (lab_cc == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    d = max(small.shape[:2])
    padded = cv2.copyMakeBorder(fov, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)   # frame edge counts as boundary
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    valid = (dist > 0.08 * d).astype(np.uint8)
    if valid.sum() < 100:
        valid = (dist > 0.03 * d).astype(np.uint8)
    f32 = fov.astype(np.float32)

    def local_mean(x, k):
        k = max(3, int(k) | 1)
        return cv2.boxFilter(x * f32, -1, (k, k)) / (cv2.boxFilter(f32, -1, (k, k)) + 1e-6)

    L = cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[..., 0], 5).astype(np.float32)
    blob = local_mean(L, d / 8) - local_mean(L, d / 3)
    g = small[..., 1]
    ks = max(3, int(d / 40) | 1)
    vessels = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
    vessels = vessels.astype(np.float32) * f32
    thr = np.percentile(vessels[fov > 0], 88) if fov.sum() else 0
    vden = local_mean((vessels > thr).astype(np.float32), d / 7)
    score = _z(blob, valid) + _z(vden, valid)
    score[valid == 0] = -1e9
    cy, cx = np.unravel_index(np.argmax(score), score.shape)
    if return_maps:
        return cx / s, cy / s, {"blob": blob, "vessels": vden, "score": score, "small": small}
    return cx / s, cy / s


def disc_crop(fundus, side_frac=DISC_SIDE):
    cx, cy = locate_disc(fundus)
    D = max(fundus.shape[:2])
    half = int(side_frac * D / 2)
    pad = cv2.copyMakeBorder(fundus, half, half, half, half, cv2.BORDER_CONSTANT, value=0)
    cx, cy = int(round(cx)) + half, int(round(cy)) + half
    return pad[cy - half:cy + half, cx - half:cx + half]


# ----------------------------------------------------------------------------- loading
def resize_pad(img, size):
    h, w = img.shape[:2]
    s = size / max(h, w)
    img = cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((size, size, 3), np.uint8)
    y0, x0 = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    out[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    return out


def load(path, v, external, ref):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    shrink = config.TRAIN["border_shrink_ratio"]
    if external:                                        # standard external pipeline (step 05)
        img, _, _ = fundus_box(img)
        img = match_color_stats(img, *ref)
        if v["region"] == "disc":
            return resize_pad(disc_crop(img), v["img_size"])
        return resize_pad(mask_border(img, shrink), v["img_size"])
    if v["region"] == "disc":
        f, _, _ = fundus_box(img)
        return resize_pad(disc_crop(f), v["img_size"])
    return resize_pad(mask_border(img, shrink), v["img_size"])  # standard HYGD pipeline


def load_all(paths, v, external, ref, tag):
    out = []
    for i, p in enumerate(paths):
        out.append(load(p, v, external, ref))
        if (i + 1) % 200 == 0:
            print(f"    [{tag}] {i + 1}/{len(paths)}")
    return out


class Cached(Dataset):
    def __init__(self, imgs, y, tf):
        self.imgs, self.y, self.tf = imgs, list(y), tf

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.tf(image=self.imgs[i])["image"], torch.tensor(self.y[i], dtype=torch.float32)


@torch.no_grad()
def predict(model, imgs, size, device):
    model.eval()
    out = []
    for x, _ in DataLoader(Cached(imgs, [0] * len(imgs), get_eval_transforms(size)), batch_size=16, shuffle=False):
        x = x.to(device)
        p = torch.sigmoid(model(x).squeeze(1)) + torch.sigmoid(model(torch.flip(x, dims=[-1])).squeeze(1))
        out.append((p / 2).float().cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- training
def train_fold(v, tr_imgs, tr_y, va_imgs, va_y, ckpt, device, seed):
    T = config.TRAIN
    set_seed(seed)
    model, _ = build_model("resnet50", T["dropout"])
    model = model.to(device)
    n_pos, n_neg = int(np.sum(tr_y)), int(len(tr_y) - np.sum(tr_y))
    crit = FocalLoss(gamma=T["focal_gamma"], alpha=n_neg / max(n_pos + n_neg, 1))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    loader = DataLoader(Cached(tr_imgs, tr_y, get_train_transforms(v["img_size"])), batch_size=v["batch"],
                        shuffle=True, drop_last=True)
    best, wait, hist = -1.0, 0, []
    for ep in range(T["epochs"]):
        model.train()
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            xm, ya, yb, lam = mixup_batch(x, y, T["mixup_alpha"])
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                logit = model(xm).squeeze(1)
                loss = (lam * crit(logit, ya) + (1 - lam) * crit(logit, yb)) / v["accum"]
            scaler.scale(loss).backward()
            if (i + 1) % v["accum"] == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        sched.step()
        auc = roc_auc_score(va_y, predict(model, va_imgs, v["img_size"], device))
        hist.append(auc)
        print(f"      epoch {ep:02d} val AUC {auc:.4f}")
        if auc > best:
            best, wait = auc, 0
            torch.save({"model_state_dict": model.state_dict(), "backbone": "resnet50", "img_size": v["img_size"],
                        "val_auc": auc, "epoch": ep}, ckpt)
        else:
            wait += 1
            if wait >= T["patience"]:
                break
    with open(os.path.join(os.path.dirname(ckpt), "history.json"), "w") as f:
        json.dump(hist, f)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- matching
def propensity_strata(sp):
    """Out-of-fold propensity (label ~ acquisition features) on dev, model refit on all dev
    for test. Returns dev/test frames with propensity and decile stratum."""
    F = pd.read_csv(os.path.join(config.RESULTS_DIR, "revision", "shortcut", "acquisition_features.csv"))
    d = sp.merge(F[["Image Name"] + ACQ], on="Image Name")
    dev, test = d[d["split"] == "dev"].copy(), d[d["split"] == "test"].copy()
    X, y, g = dev[ACQ].values.astype(float), (dev["Label"] == "GON+").astype(int).values, dev["Patient"].values
    oof = np.zeros(len(dev))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        oof[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X, y)
    dev["prop"] = oof
    test["prop"] = full.predict_proba(test[ACQ].values.astype(float))[:, 1]
    edges = np.quantile(oof, np.linspace(0.1, 0.9, 9))
    dev["stratum"], test["stratum"] = np.digitize(dev["prop"], edges), np.digitize(test["prop"], edges)
    return dev, test


def balance(df, seed=42):
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in df.groupby("stratum"):
        pos, neg = g[g["Label"] == "GON+"], g[g["Label"] == "GON-"]
        n = min(len(pos), len(neg))
        for part in (pos, neg):
            keep.extend(rng.choice(part.index.values, n, replace=False).tolist())
    return df.loc[sorted(keep)]


def acq_cv_auc(df):
    F = pd.read_csv(os.path.join(config.RESULTS_DIR, "revision", "shortcut", "acquisition_features.csv"))
    d = df[["Image Name", "Patient", "Label"]].merge(F[["Image Name"] + ACQ], on="Image Name")
    X, y, g = d[ACQ].values.astype(float), (d["Label"] == "GON+").astype(int).values, d["Patient"].values
    aucs = []
    for rep in range(5):
        oof = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, y, g):
            oof[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


# ----------------------------------------------------------------------------- disc check
def check_disc_localisation():
    out = {}
    og = build_origa_df(config.ORIGA_LABELS_CSV, config.ORIGA_IMAGES_DIR)
    hits, n = [], 0
    for _, r in og.iterrows():
        mp = os.path.join(config.ORIGA_MASKS_DIR, os.path.splitext(r["Filename"])[0] + ".png")
        m = cv2.imread(mp, cv2.IMREAD_UNCHANGED)
        if m is None:
            continue
        img = cv2.cvtColor(cv2.imread(r["image_path"]), cv2.COLOR_BGR2RGB)
        if m.ndim == 3:
            m = m[..., 0]
        if m.shape[:2] != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        f, x0, y0 = fundus_box(img)
        cx, cy = locate_disc(f)
        X, Y = int(round(cx + x0)), int(round(cy + y0))
        disc = m >= 1
        ys, xs = np.nonzero(disc)
        inside = bool(0 <= Y < disc.shape[0] and 0 <= X < disc.shape[1] and disc[Y, X])
        # does the crop contain the whole expert disc?
        half = DISC_SIDE * max(f.shape[:2]) / 2
        whole = bool(len(xs) and xs.min() >= X - half and xs.max() <= X + half and ys.min() >= Y - half and ys.max() <= Y + half)
        hits.append((inside, whole))
    h = np.array(hits)
    out["origa"] = {"n": int(len(h)), "centre_inside_disc": float(h[:, 0].mean()), "disc_fully_in_crop": float(h[:, 1].mean())}
    cont = getattr(config, "PAPILA_CONTOURS_DIR", os.path.join(config.PAPILA_ROOT, "ExpertsSegmentations", "Contours"))
    pp = build_papila_df(config.PAPILA_ROOT)
    hits = []
    for name in pp["Image Name"]:
        cf = os.path.join(cont, name.replace(".jpg", "_disc_exp1.txt"))
        if not os.path.exists(cf):
            continue
        pts = np.loadtxt(cf).astype(np.float32)
        img = cv2.cvtColor(cv2.imread(os.path.join(config.PAPILA_ROOT, "FundusImages", name)), cv2.COLOR_BGR2RGB)
        f, x0, y0 = fundus_box(img)
        cx, cy = locate_disc(f)
        X, Y = cx + x0, cy + y0
        inside = cv2.pointPolygonTest(pts.reshape(-1, 1, 2), (float(X), float(Y)), False) >= 0
        half = DISC_SIDE * max(f.shape[:2]) / 2
        whole = bool(pts[:, 0].min() >= X - half and pts[:, 0].max() <= X + half and
                     pts[:, 1].min() >= Y - half and pts[:, 1].max() <= Y + half)
        hits.append((inside, whole))
    h = np.array(hits)
    if len(h):
        out["papila"] = {"n": int(len(h)), "centre_inside_disc": float(h[:, 0].mean()), "disc_fully_in_crop": float(h[:, 1].mean())}
    for k, r in out.items():
        print(f"  disc localisation {k}: centre inside expert disc {r['centre_inside_disc'] * 100:.1f}%, "
              f"whole disc inside crop {r['disc_fully_in_crop'] * 100:.1f}% (n={r['n']})")
    # visual check on HYGD: 64 random images, located centre and crop box drawn on the thumbnail
    df = pd.read_csv(config.HYGD_LABELS_CSV)
    df.columns = [c.strip() for c in df.columns]
    names = df["Image Name"].sample(64, random_state=0).tolist()
    tiles = []
    for n in names:
        f, _, _ = fundus_box(cv2.cvtColor(cv2.imread(os.path.join(config.HYGD_IMAGES_DIR, n)), cv2.COLOR_BGR2RGB))
        cx, cy = locate_disc(f)
        t = cv2.resize(f, (200, 200), interpolation=cv2.INTER_AREA)
        sx, sy = 200 / f.shape[1], 200 / f.shape[0]
        half = DISC_SIDE * max(f.shape[:2]) / 2
        cv2.rectangle(t, (int((cx - half) * sx), int((cy - half) * sy)), (int((cx + half) * sx), int((cy + half) * sy)), (0, 255, 0), 2)
        cv2.circle(t, (int(cx * sx), int(cy * sy)), 4, (0, 255, 255), -1)
        cv2.putText(t, n.replace(".jpg", ""), (4, 194), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(t)
    rows = [np.hstack(tiles[i:i + 8]) for i in range(0, 64, 8)]
    cv2.imwrite(os.path.join(OUT, "disc_crops_preview.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    save_json(out, os.path.join(OUT, "disc_localisation.json"))
    return out


# ----------------------------------------------------------------------------- evaluation
def evaluate(name, P, sp, ext, dev_matched_test, base=None):
    """P: dict with oof (dev rows), test, origa, papila probabilities."""
    T, nb, bs = config.TRAIN, config.EVAL["n_bootstrap"], config.EVAL["bootstrap_seed"]
    dev, test = sp[sp["split"] == "dev"], sp[sp["split"] == "test"]
    yd = (dev["Label"] == "GON+").astype(int).values
    thr = find_threshold_for_sensitivity(yd, P["oof"], T["target_sensitivity"])
    r = {"threshold": thr, "oof_auc": float(roc_auc_score(yd, P["oof"]))}
    yt = (test["Label"] == "GON+").astype(int).values

    def block(y, p, pats, key, bp=None):
        d = pd.DataFrame({"label": y, "prob": p, "patient": pats})
        m = binary_metrics(y, p, thr)
        e = {"auc": m["auc"], "auc_ci": cluster_bootstrap(d, thr, nb, bs)["auc"], "sensitivity": m["sensitivity"],
             "specificity": m["specificity"], "balanced_accuracy": m["balanced_accuracy"], "n": int(len(y))}
        if bp is not None:
            e["delong_p_vs_baseline"] = delong_test(y, p, bp)[2]
            e["baseline_auc"] = float(roc_auc_score(y, bp))
        r[key] = e

    B = base or {}
    block(yt, P["test"], test["Patient"].values, "hygd_test", B.get("test"))
    tp = test.assign(prob=P["test"]).groupby("Patient").agg(y=("Label", lambda s: int(s.iloc[0] == "GON+")), p=("prob", "mean"))
    r["hygd_test_patient_auc"] = float(roc_auc_score(tp["y"], tp["p"]))
    mt = test.index.isin(dev_matched_test.index)
    block(yt[mt], P["test"][mt], test["Patient"].values[mt], "hygd_test_matched",
          B["test"][mt] if base is not None else None)
    for k in ["origa", "papila"]:
        block(ext[k]["y"].values, P[k], ext[k]["patient"].values, k, B.get(k))
    line = (f"  {name:10s} OOF {r['oof_auc']:.3f} | test {r['hygd_test']['auc']:.3f} (patient {r['hygd_test_patient_auc']:.3f})"
            f" | matched test {r['hygd_test_matched']['auc']:.3f} | ORIGA {r['origa']['auc']:.3f} | PAPILA {r['papila']['auc']:.3f}")
    print(line)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--check-disc-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")

    if args.check_disc_only or "disc_crop" in args.variants:
        print("\nOptic-disc localisation check")
        check_disc_localisation()
        if args.check_disc_only:
            return

    sp = pd.read_csv(os.path.join(config.RUNS[config.REFERENCE_SEED], "labels_with_splits.csv"))
    sp["path"] = [os.path.join(config.HYGD_IMAGES_DIR, n) for n in sp["Image Name"]]
    sp["y"] = (sp["Label"] == "GON+").astype(int)
    pp = build_papila_df(config.PAPILA_ROOT)
    og = build_origa_df(config.ORIGA_LABELS_CSV, config.ORIGA_IMAGES_DIR)
    ext = {"papila": pd.DataFrame({"path": [os.path.join(config.PAPILA_ROOT, "FundusImages", n) for n in pp["Image Name"]],
                                   "name": pp["Image Name"], "patient": pp["Patient"].astype(int),
                                   "y": (pp["Label"] == "GON+").astype(int)}),
           "origa": pd.DataFrame({"path": og["image_path"], "name": og["Filename"], "patient": np.arange(len(og)),
                                  "y": og["label"].astype(int)})}
    rm, rs, _ = compute_reference_color_stats(config.HYGD_IMAGES_DIR, config.EVAL["n_color_reference_samples"])

    dev_p, test_p = propensity_strata(sp)
    matched_dev, matched_test = balance(dev_p), balance(test_p)
    match_info = {"dev_images_all": int(len(dev_p)), "dev_images_matched": int(len(matched_dev)),
                  "dev_patients_matched": int(matched_dev["Patient"].nunique()),
                  "dev_gon_pos_matched": int((matched_dev["Label"] == "GON+").sum()),
                  "acq_cv_auc_dev_all": acq_cv_auc(dev_p), "acq_cv_auc_dev_matched": acq_cv_auc(matched_dev),
                  "test_images_matched": int(len(matched_test)), "test_patients_matched": int(matched_test["Patient"].nunique())}
    save_json(match_info, os.path.join(OUT, "matched_subset.json"))
    print(f"\nAcquisition-matched development subset: {match_info['dev_images_matched']}/{match_info['dev_images_all']} "
          f"images, acquisition CV AUC {match_info['acq_cv_auc_dev_all']:.3f} -> {match_info['acq_cv_auc_dev_matched']:.3f}")
    matched_test = sp[sp["Image Name"].isin(matched_test["Image Name"])]

    results = {}
    preds = {}

    def run_variant(name, v, train_new):
        print(f"\n=== {name} ===")
        imgs = load_all(sp["path"], v, False, None, f"HYGD {name}")
        ext_imgs = {k: load_all(e["path"], v, True, (rm, rs), f"{k} {name}") for k, e in ext.items()}
        dev_idx = np.where(sp["split"] == "dev")[0]
        allowed = set(matched_dev["Image Name"]) if v["subset"] == "matched" else set(sp["Image Name"])
        oof = np.full(len(sp), np.nan)
        P = {"test": [], "origa": [], "papila": []}
        for fold in range(config.TRAIN["n_folds"]):
            if train_new:
                ck = os.path.join(RUNS_OUT, name, f"resnet50_fold{fold}", "best_model.pt")
                if not os.path.exists(ck):
                    os.makedirs(os.path.dirname(ck), exist_ok=True)
                    tr = [i for i in dev_idx if sp.at[i, "fold"] != fold and sp.at[i, "Image Name"] in allowed]
                    va = [i for i in dev_idx if sp.at[i, "fold"] == fold and sp.at[i, "Image Name"] in allowed]
                    if len(set(sp["y"].values[va])) < 2:          # matched subset left one class: use the whole fold
                        va = [i for i in dev_idx if sp.at[i, "fold"] == fold]
                    print(f"    fold {fold}: train {len(tr)} / val {len(va)} images")
                    train_fold(v, [imgs[i] for i in tr], sp["y"].values[tr], [imgs[i] for i in va], sp["y"].values[va],
                               ck, device, config.REFERENCE_SEED + fold)
                model, _, _, _ = load_ensemble_member(os.path.dirname(ck), config.TRAIN["dropout"], device)
            else:
                model, _, _, _ = load_ensemble_member(os.path.join(config.checkpoints_dir(config.REFERENCE_SEED),
                                                                   f"resnet50_fold{fold}"), config.TRAIN["dropout"], device)
            va_all = [i for i in dev_idx if sp.at[i, "fold"] == fold]
            oof[va_all] = predict(model, [imgs[i] for i in va_all], v["img_size"], device)
            te = np.where(sp["split"] == "test")[0]
            P["test"].append(predict(model, [imgs[i] for i in te], v["img_size"], device))
            for k in ["origa", "papila"]:
                P[k].append(predict(model, ext_imgs[k], v["img_size"], device))
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        out = {k: np.mean(val, axis=0) for k, val in P.items()}
        out["oof"] = oof[dev_idx]
        rows = [pd.DataFrame({"dataset": "hygd_dev_oof", "name": sp["Image Name"].values[dev_idx], "prob": out["oof"]}),
                pd.DataFrame({"dataset": "hygd_test", "name": sp.loc[sp["split"] == "test", "Image Name"].values, "prob": out["test"]})]
        rows += [pd.DataFrame({"dataset": k, "name": ext[k]["name"].values, "prob": out[k]}) for k in ["origa", "papila"]]
        pd.concat(rows).to_csv(os.path.join(OUT, f"{name}_predictions.csv"), index=False)
        return out

    test_df = sp[sp["split"] == "test"]
    preds["baseline"] = run_variant("baseline", BASELINE, False)
    results["baseline"] = evaluate("baseline", preds["baseline"], sp, ext, test_df[test_df.index.isin(matched_test.index)])
    for name in args.variants:
        preds[name] = run_variant(name, VARIANTS[name], True)
        results[name] = evaluate(name, preds[name], sp, ext, test_df[test_df.index.isin(matched_test.index)],
                                 base=preds["baseline"])
        save_json({"matched_subset": match_info, **results}, os.path.join(OUT, "variants.json"))
    save_json({"matched_subset": match_info, **results}, os.path.join(OUT, "variants.json"))
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
