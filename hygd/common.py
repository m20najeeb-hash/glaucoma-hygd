"""
hygd/common.py -- core data, model and training code.

Copied verbatim from Fmodel_v5_final.py (the script that trained the final
ensemble), with one change: predict_probs() converts patient IDs to plain
ints (the fix introduced in recompute_v5_fixed.py).
"""

import os
import random

import cv2
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from tqdm import tqdm


LABEL_MAP = {"GON-": 0, "GON+": 1}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# Border masking
# ---------------------------------------------------------------------
def mask_border(image: np.ndarray, shrink_ratio: float) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    radius = int(min(h, w) / 2 * shrink_ratio)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)
    result = image.copy()
    result[mask == 0] = 0
    return result


# ---------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------
def get_train_transforms(img_size: int) -> A.Compose:
    hole = max(img_size // 16, 1)
    return A.Compose([
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, fill=0),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=20, border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.7),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=15, p=0.4),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.3),
        A.ImageCompression(quality_range=(60, 100), p=0.3),
        A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=0.3),
        A.Downscale(scale_range=(0.7, 0.95), p=0.2),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.CLAHE(clip_limit=2.0, p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.15),
        A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(hole, hole),
                         hole_width_range=(hole, hole), fill=0, p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_eval_transforms(img_size: int) -> A.Compose:
    return A.Compose([
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, fill=0),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------
class HYGDDataset(Dataset):
    def __init__(self, df: pd.DataFrame, images_dir: str, transform: A.Compose, shrink_ratio: float):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform
        self.shrink_ratio = shrink_ratio

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.images_dir, row["Image Name"])
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = mask_border(image, self.shrink_ratio)
        image = self.transform(image=image)["image"]
        label = LABEL_MAP[row["Label"]]
        return {
            "image": image,
            "label": torch.tensor(label, dtype=torch.float32),
            "patient": int(row["Patient"]),
            "image_name": row["Image Name"],
        }


# ---------------------------------------------------------------------
# Patient-level splitting
# ---------------------------------------------------------------------
def make_splits(labels_csv: str, test_size: float, n_folds: int, seed: int) -> pd.DataFrame:
    df = pd.read_csv(labels_csv)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df.columns = [c.strip() for c in df.columns]

    patient_df = df.groupby("Patient")["Label"].first().reset_index()

    dev_patients, test_patients = train_test_split(
        patient_df, test_size=test_size, stratify=patient_df["Label"], random_state=seed,
    )

    df["split"] = "dev"
    df.loc[df["Patient"].isin(test_patients["Patient"]), "split"] = "test"

    dev_df = df[df["split"] == "dev"].copy()
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    df["fold"] = -1
    y = dev_df["Label"].values
    groups = dev_df["Patient"].values
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(dev_df, y, groups)):
        fold_patient_rows = dev_df.iloc[val_idx]
        df.loc[df["Patient"].isin(fold_patient_rows["Patient"]), "fold"] = fold_idx

    for f in range(n_folds):
        fold_patients = set(df.loc[df["fold"] == f, "Patient"])
        other_patients = set(df.loc[(df["fold"] != f) & (df["split"] == "dev"), "Patient"])
        assert not (fold_patients & other_patients), f"Leakage in fold {f}!"
    test_patient_set = set(df.loc[df["split"] == "test", "Patient"])
    dev_patient_set = set(df.loc[df["split"] == "dev", "Patient"])
    assert not (test_patient_set & dev_patient_set), "Leakage between dev/test!"

    print(f"Total: {df['Patient'].nunique()} patients, {len(df)} images")
    for name in ["dev", "test"]:
        sub = df[df["split"] == name]
        counts = sub["Label"].value_counts()
        print(f"{name.upper():5s}: {sub['Patient'].nunique():3d} patients, {len(sub):3d} images | "
              f"GON+ {counts.get('GON+', 0)} / GON- {counts.get('GON-', 0)}")
    for f in range(n_folds):
        sub = df[df["fold"] == f]
        counts = sub["Label"].value_counts()
        print(f"  fold {f}: {sub['Patient'].nunique():3d} patients, {len(sub):3d} images | "
              f"GON+ {counts.get('GON+', 0)} / GON- {counts.get('GON-', 0)}")

    return df


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------
def build_model(backbone: str, dropout: float, pretrained: bool = True):
    net = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
    feat_dim = net.num_features

    if backbone == "resnet50":
        freeze = True
        for name, module in net.named_children():
            if name == "layer3":
                freeze = False
            for p in module.parameters():
                p.requires_grad = not freeze
        target_layer = net.layer4[-1]

    elif backbone == "efficientnet_b3":
        blocks = list(net.blocks)
        n_freeze = int(len(blocks) * 0.6)
        for i, block in enumerate(blocks):
            for p in block.parameters():
                p.requires_grad = i >= n_freeze
        for p in net.conv_stem.parameters():
            p.requires_grad = False
        for p in net.bn1.parameters():
            p.requires_grad = False
        target_layer = net.conv_head

    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, 1))
    model = nn.Sequential(net, head)
    return model, target_layer


# ---------------------------------------------------------------------
# Focal Loss
# ---------------------------------------------------------------------
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float = 0.5):
        super().__init__()
        self.gamma = gamma
        self.alpha = float(alpha)

    def forward(self, logits, targets):
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        return (alpha_t * (1.0 - p_t).clamp_min(1e-8).pow(self.gamma) * bce).mean()


def mixup_batch(images: torch.Tensor, labels: torch.Tensor, alpha: float):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(images.size(0), device=images.device)
    return lam * images + (1 - lam) * images[idx], labels, labels[idx], lam


# ---------------------------------------------------------------------
# Train / eval epoch
# ---------------------------------------------------------------------
def run_epoch(model, loader, criterion, optimizer, device, scaler, threshold,
              train: bool, use_mixup: bool = False, mixup_alpha: float = 0.2):
    model.train() if train else model.eval()
    total_loss, total_n = 0.0, 0
    all_labels, all_probs = [], []

    with torch.set_grad_enabled(train):
        for batch in tqdm(loader, leave=False):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            original_labels = labels.detach()

            if train:
                optimizer.zero_grad(set_to_none=True)

            if train and use_mixup:
                images_m, la, lb, lam = mixup_batch(images, labels, mixup_alpha)
                with torch.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
                    logits = model(images_m).squeeze(1)
                    loss = lam * criterion(logits, la) + (1.0 - lam) * criterion(logits, lb)
            else:
                with torch.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
                    logits = model(images).squeeze(1)
                    loss = criterion(logits, labels)

            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            probs = torch.sigmoid(logits).detach()
            total_n += labels.size(0)
            total_loss += loss.item() * labels.size(0)
            all_labels.extend(original_labels.cpu().numpy().astype(int).tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    y_true = np.asarray(all_labels, dtype=np.int64)
    y_prob = np.asarray(all_probs, dtype=np.float32)
    avg_loss = total_loss / max(total_n, 1)

    if train and use_mixup:
        # hard-label accuracy on mixed-up images is not a meaningful metric
        acc, auc = float("nan"), float("nan")
    else:
        acc = accuracy_score(y_true, (y_prob >= threshold).astype(np.int64))
        try:
            auc = roc_auc_score(y_true, y_prob)
        except ValueError:
            auc = float("nan")
    return avg_loss, acc, auc


# ---------------------------------------------------------------------
# TTA prediction
# ---------------------------------------------------------------------
@torch.no_grad()
def predict_probs(model, loader, device, use_tta: bool):
    model.eval()
    all_labels, all_probs, all_names, all_patients = [], [], [], []
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"]
        logits = model(images).squeeze(1)
        probs = torch.sigmoid(logits)
        if use_tta:
            flipped = torch.flip(images, dims=[-1])
            logits_f = model(flipped).squeeze(1)
            probs = (probs + torch.sigmoid(logits_f)) / 2.0
        all_probs.extend(probs.cpu().numpy().tolist())
        all_labels.extend(labels.numpy().tolist())
        all_names.extend(batch["image_name"])
        # patient IDs arrive as a batched tensor; convert to plain ints so that
        # downstream groupby("patient") merges correctly (bug fixed in recompute_v5_fixed.py)
        patient_batch = batch["patient"]
        if torch.is_tensor(patient_batch):
            all_patients.extend(patient_batch.cpu().numpy().tolist())
        else:
            all_patients.extend([int(p) for p in patient_batch])
    return pd.DataFrame({
        "image_name": all_names, "patient": all_patients,
        "label": all_labels, "prob": all_probs,
    })


# ---------------------------------------------------------------------
# Threshold calibration
# ---------------------------------------------------------------------
def find_threshold_for_sensitivity(y_true, y_prob, target_sensitivity: float = 0.95) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    best = None
    for t in np.unique(y_prob)[::-1]:
        pred = (y_prob >= t).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        fn = np.sum((pred == 0) & (y_true == 1))
        sens = tp / max(tp + fn, 1)
        if sens >= target_sensitivity:
            best = float(t)
            break
    return best if best is not None else float(np.nextafter(y_prob.min(), -np.inf))


def load_ensemble_member(run_dir, dropout, device):
    """Load one trained member from <run_dir>/best_model.pt (run_dir = .../<backbone>_fold<k>)."""
    ckpt = torch.load(os.path.join(run_dir, "best_model.pt"), map_location=device)
    backbone = ckpt.get("backbone", os.path.basename(run_dir).rsplit("_fold", 1)[0])
    model, target_layer = build_model(backbone, dropout, pretrained=False)
    model = model.to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, target_layer, backbone, ckpt


def make_deterministic():
    """Deterministic cuDNN for evaluation runs (inference is then repeatable)."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

