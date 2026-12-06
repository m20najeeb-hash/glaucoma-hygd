"""
01_train.py -- train the 10-model ensemble (5 folds x ResNet50/EfficientNet-B3) for one seed.

Training code is copied from Fmodel_v5_final.py (seed 42) / multiseed_run.py (seeds 123, 2024).
GPU training is not bit-for-bit repeatable, so a new run gives slightly different
numbers; the paper's results come from the checkpoints listed in config.RUNS.

Usage:
    python scripts/01_train.py --seed 42
    python scripts/01_train.py --seed 123
    python scripts/01_train.py --seed 2024
Then evaluate with scripts/02_evaluate_internal.py --seed <seed>.

Time: about 4-6 h per seed on a GTX 1050 Ti (4 GB).
"""
import os
import sys
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.common import (set_seed, make_splits, HYGDDataset, get_train_transforms, get_eval_transforms,
                         build_model, FocalLoss, run_epoch, predict_probs)


def plot_avg_curves(all_histories, out_dir):
    max_len = max(len(h) for h in all_histories)

    def pad(vals):
        return vals + [vals[-1]] * (max_len - len(vals))

    val_losses = np.array([pad([e["val_loss"] for e in h]) for h in all_histories])
    val_accs = np.array([pad([e["val_acc"] for e in h]) for h in all_histories])
    train_losses = np.array([pad([e["train_loss"] for e in h]) for h in all_histories])
    epochs = np.arange(max_len)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(epochs, train_losses.mean(axis=0), label="Train loss (avg)")
    ax.plot(epochs, val_losses.mean(axis=0), label="Val loss (avg)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("Loss curves (averaged across folds/backbones)")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "loss_curves.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(epochs, val_accs.mean(axis=0), label="Val accuracy (avg)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy"); ax.set_title("Validation accuracy curve (averaged)")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "accuracy_curves.png"), dpi=150)
    plt.close(fig)



def train_one_run(cfg, fold: int, backbone: str, df: pd.DataFrame, device: str):
    train_df = df[(df["split"] == "dev") & (df["fold"] != fold)].reset_index(drop=True)
    val_df = df[(df["split"] == "dev") & (df["fold"] == fold)].reset_index(drop=True)
    assert not (set(train_df["Patient"]) & set(val_df["Patient"])), "Leakage between train/val!"

    train_ds = HYGDDataset(train_df, cfg["images_dir"], get_train_transforms(cfg["img_size"]), cfg["border_shrink_ratio"])
    val_ds = HYGDDataset(val_df, cfg["images_dir"], get_eval_transforms(cfg["img_size"]), cfg["border_shrink_ratio"])

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                               num_workers=cfg["num_workers"], drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    model, target_layer = build_model(backbone, cfg["dropout"])
    model = model.to(device)

    n_pos = int((train_df["Label"] == "GON+").sum())
    n_neg = int((train_df["Label"] == "GON-").sum())

    if cfg["use_focal_loss"]:
        alpha = n_neg / max(n_pos + n_neg, 1)
        criterion = FocalLoss(gamma=cfg["focal_gamma"], alpha=alpha)
    else:
        pos_weight = torch.tensor(n_neg / max(n_pos, 1), device=device, dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    run_name = f"{backbone}_fold{fold}"
    run_dir = os.path.join(cfg["out_dir"], "checkpoints", run_name)
    os.makedirs(run_dir, exist_ok=True)

    history = []
    best_val_auc, best_epoch, patience_counter = -1.0, -1, 0
    ckpt_path = os.path.join(run_dir, "best_model.pt")

    for epoch in range(cfg["epochs"]):
        train_loss, train_acc, train_auc = run_epoch(
            model, train_loader, criterion, optimizer, device, scaler, cfg["monitor_threshold"],
            train=True, use_mixup=cfg["use_mixup"], mixup_alpha=cfg["mixup_alpha"])
        val_loss, val_acc, val_auc = run_epoch(
            model, val_loader, criterion, optimizer, device, scaler, cfg["monitor_threshold"], train=False)
        scheduler.step()

        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                         "val_loss": val_loss, "val_acc": val_acc, "val_auc": val_auc})
        print(f"[{run_name}] epoch {epoch:02d} | train_loss={train_loss:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_auc={val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc, best_epoch, patience_counter = val_auc, epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "backbone": backbone,
                        "img_size": cfg["img_size"], "val_auc": val_auc, "epoch": epoch}, ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= cfg["patience"]:
                print(f"[{run_name}] early stopping at epoch {epoch} (best epoch {best_epoch}, val_auc={best_val_auc:.4f})")
                break

    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    oof_preds = predict_probs(model, val_loader, device, use_tta=cfg["use_tta"])

    return history, oof_preds, ckpt_path, backbone, best_val_auc



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()

    cfg = dict(config.TRAIN)
    cfg.update({"seed": args.seed, "labels_csv": config.HYGD_LABELS_CSV,
                "images_dir": config.HYGD_IMAGES_DIR, "out_dir": config.RUNS[args.seed]})
    os.makedirs(cfg["out_dir"], exist_ok=True)
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} | seed {cfg['seed']} | output -> {cfg['out_dir']}")

    df = make_splits(cfg["labels_csv"], cfg["test_size"], cfg["n_folds"], cfg["seed"])
    df.to_csv(os.path.join(cfg["out_dir"], "labels_with_splits.csv"), index=False)

    all_histories = []
    for backbone in cfg["backbones"]:
        for fold in range(cfg["n_folds"]):
            history, _, _, _, _ = train_one_run(cfg, fold, backbone, df, device)
            all_histories.append(history)

    plot_avg_curves(all_histories, cfg["out_dir"])
    print(f"\nTraining finished. Checkpoints in {os.path.join(cfg['out_dir'], 'checkpoints')}")
    print(f"Next: python scripts/02_evaluate_internal.py --seed {cfg['seed']}")


if __name__ == "__main__":
    main()
