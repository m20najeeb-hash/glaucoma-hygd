"""
hygd/ablation_retrain.py -- single-fold retraining used for Table 3b.
Copied from delong_significance.py (stage 2).
"""
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import roc_auc_score

from hygd.common import (set_seed, HYGDDataset, get_eval_transforms, build_model, mixup_batch,
                         IMAGENET_MEAN, IMAGENET_STD)


# ---------------------------------------------------------------------
def get_train_transforms(img_size, use_domain_randomization: bool):
    hole = max(img_size // 16, 1)
    base = [
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, fill=0),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=20, border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.7),
    ]
    if use_domain_randomization:
        base += [
            A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=15, p=0.4),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.3),
            A.ImageCompression(quality_range=(60, 100), p=0.3),
            A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=0.3),
            A.Downscale(scale_range=(0.7, 0.95), p=0.2),
        ]
    base += [
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.CLAHE(clip_limit=2.0, p=0.3),
        A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(hole, hole),
                         hole_width_range=(hole, hole), fill=0, p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ]
    return A.Compose(base)


@torch.no_grad()
def predict_probs_arrays(model, loader, device, use_tta):
    model.eval()
    all_labels, all_probs, all_names = [], [], []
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
    return np.array(all_labels), np.array(all_probs), list(all_names)


def train_and_predict(cfg, df, use_mixup, use_domain_rand, device, label):
    set_seed(cfg["seed"])
    fold = cfg["ablation_fold"]
    train_df = df[(df["split"] == "dev") & (df["fold"] != fold)].reset_index(drop=True)
    val_df = df[(df["split"] == "dev") & (df["fold"] == fold)].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    train_ds = HYGDDataset(train_df, cfg["images_dir"], get_train_transforms(cfg["img_size"], use_domain_rand), cfg["border_shrink_ratio"])
    val_ds = HYGDDataset(val_df, cfg["images_dir"], get_eval_transforms(cfg["img_size"]), cfg["border_shrink_ratio"])
    test_ds = HYGDDataset(test_df, cfg["images_dir"], get_eval_transforms(cfg["img_size"]), cfg["border_shrink_ratio"])

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    model = build_model("resnet50", cfg["dropout"])[0].to(device)
    n_pos = (train_df["Label"] == "GON+").sum()
    n_neg = (train_df["Label"] == "GON-").sum()
    pos_weight = torch.tensor(n_neg / max(n_pos, 1), device=device, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    best_val_auc, patience_counter, best_state = -1.0, 0, None

    for epoch in range(cfg["epochs"]):
        model.train()
        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            if use_mixup:
                images_m, la, lb, lam = mixup_batch(images, labels, 0.2)
                with torch.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
                    logits = model(images_m).squeeze(1)
                    loss = lam * criterion(logits, la) + (1 - lam) * criterion(logits, lb)
            else:
                with torch.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
                    logits = model(images).squeeze(1)
                    loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        val_labels, val_probs, _ = predict_probs_arrays(model, val_loader, device, use_tta=False)
        val_auc = roc_auc_score(val_labels, val_probs)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    test_labels, test_probs, test_names = predict_probs_arrays(model, test_loader, device, use_tta=cfg["use_tta"])
    print(f"  [{label}] test_auc={roc_auc_score(test_labels, test_probs):.4f}")
    return {"labels": test_labels, "probs": test_probs, "names": test_names}


