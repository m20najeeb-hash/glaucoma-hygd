"""
hygd/external.py -- PAPILA / ORIGA loading and the external-image preprocessing
(crop to fundus circle -> colour matching to HYGD statistics -> border mask).

Copied verbatim from papila_rerun_final_ensemble.py and
origa_external_validation_ensemble.py (ORIGA_model.py).
"""
import os
import random

import cv2
import numpy as np
import pandas as pd
import torch

from hygd.common import mask_border, get_eval_transforms, LABEL_MAP


PAPILA_COLUMNS = [
    "ID", "Age", "Gender", "Diagnosis",
    "dioptre_1", "dioptre_2", "astigmatism",
    "Phakic_Pseudophakic", "IOP_Pneumatic", "IOP_Perkins",
    "Pachymetry", "Axial_Length", "VF_MD",
]

def load_papila_eye_labels(xlsx_path, eye_suffix):
    raw = pd.read_excel(xlsx_path, header=None, skiprows=3)
    raw = raw.iloc[:, :len(PAPILA_COLUMNS)]
    raw.columns = PAPILA_COLUMNS
    raw = raw.dropna(subset=["ID"]).copy()
    raw["patient_num"] = raw["ID"].astype(str).str.extract(r"(\d+)").astype(int)
    raw["Image Name"] = raw["patient_num"].apply(lambda n: f"RET{n:03d}{eye_suffix}.jpg")
    raw["Diagnosis"] = pd.to_numeric(raw["Diagnosis"], errors="coerce")
    raw["Label"] = raw["Diagnosis"].map(lambda d: "GON+" if d in (1, 2) else "GON-")
    raw["Patient"] = raw["patient_num"]
    return raw[["Image Name", "Patient", "Label", "Diagnosis"]]


def build_papila_df(papila_root):
    od = load_papila_eye_labels(os.path.join(papila_root, "ClinicalData", "patient_data_od.xlsx"), "OD")
    os_ = load_papila_eye_labels(os.path.join(papila_root, "ClinicalData", "patient_data_os.xlsx"), "OS")
    df = pd.concat([od, os_], ignore_index=True)
    images_dir = os.path.join(papila_root, "FundusImages")
    df["exists"] = df["Image Name"].apply(lambda n: os.path.exists(os.path.join(images_dir, n)))
    missing = (~df["exists"]).sum()
    if missing:
        print(f"Warning: {missing} images from clinical data not found on disk, dropping them.")
    df = df[df["exists"]].drop(columns=["exists"]).reset_index(drop=True)
    return df


def build_origa_df(labels_csv: str, images_dir: str) -> pd.DataFrame:
    df = pd.read_csv(labels_csv)
    df["label"] = df["Glaucoma"].astype(int)  # already 0/1
    df["image_path"] = df["Filename"].apply(lambda f: os.path.join(images_dir, f))
    df["exists"] = df["image_path"].apply(os.path.exists)
    missing = (~df["exists"]).sum()
    if missing:
        print(f"Warning: {missing} images listed in OrigaList.csv not found on disk, dropping them.")
    df = df[df["exists"]].reset_index(drop=True)
    return df


def crop_to_fundus_circle(image, pad_frac=0.02):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    side = int(max(w, h) * (1 + pad_frac))
    cx, cy = x + w // 2, y + h // 2
    x0, y0 = max(cx - side // 2, 0), max(cy - side // 2, 0)
    x1, y1 = min(x0 + side, image.shape[1]), min(y0 + side, image.shape[0])
    cropped = image[y0:y1, x0:x1]
    return cropped if cropped.size else image


def foreground_mask(image, thresh=10):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return gray > thresh


def compute_reference_color_stats(images_dir, n_samples, seed=42):
    all_files = [f for f in os.listdir(images_dir) if f.lower().endswith(".jpg")]
    random.seed(seed)
    sample = random.sample(all_files, min(n_samples, len(all_files)))
    means, stds, count = np.zeros(3), np.zeros(3), 0
    for fname in sample:
        img = cv2.imread(os.path.join(images_dir, fname))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        mask = foreground_mask(img)
        if mask.sum() == 0:
            continue
        for c in range(3):
            channel = img[..., c][mask]
            means[c] += channel.mean(); stds[c] += channel.std()
        count += 1
    return means / count, stds / count, count


def match_color_stats(image, ref_mean, ref_std):
    img = image.astype(np.float32)
    mask = foreground_mask(image)
    if mask.sum() == 0:
        return image
    for c in range(3):
        channel = img[..., c]
        fg = channel[mask]
        cur_mean, cur_std = fg.mean(), fg.std() + 1e-6
        channel[mask] = (fg - cur_mean) / cur_std * ref_std[c] + ref_mean[c]
        img[..., c] = channel
    return np.clip(img, 0, 255).astype(np.uint8)


def load_and_preprocess(image_path, img_size, shrink_ratio, ref_mean, ref_std):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = crop_to_fundus_circle(image)
    image = match_color_stats(image, ref_mean, ref_std)
    image = mask_border(image, shrink_ratio)
    transform = get_eval_transforms(img_size)
    tensor = transform(image=image)["image"].unsqueeze(0)
    return tensor


@torch.no_grad()
def predict_one_model(model, tensor, device, use_tta):
    logit = model(tensor.to(device)).squeeze()
    prob = torch.sigmoid(logit).item()
    if use_tta:
        flipped = torch.flip(tensor, dims=[-1])
        logit_f = model(flipped.to(device)).squeeze()
        prob_f = torch.sigmoid(logit_f).item()
        prob = (prob + prob_f) / 2.0
    return prob
