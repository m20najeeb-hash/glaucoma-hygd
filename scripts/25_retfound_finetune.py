"""
25_retfound_finetune.py -- RETFound with fine-tuning, on the same budget as the CNN (revision 2).

Step 20 compared RETFound only as a frozen-feature linear probe, while the CNNs were
fine-tuned, which reviewers called an unequal comparison. Fully fine-tuning ViT-L
(304 M parameters) does not fit a 4 GB GPU, so RETFound is fine-tuned here with the
same partial budget the CNNs received in step 07: the last stage (the last 2 of 24
transformer blocks) plus the pooled-feature norm and a new head; everything before is
frozen and run without gradients. Mixed precision, fp32 master weights.

  A  Transfer. Trained on the HYGD development set with the seed-42 fold-0 split used by
     the ResNet50 fold-0 member (train = folds 1-4, early stopping on fold 0; up to 40
     epochs, patience 8, AdamW lr 1e-4, weight decay 1e-4, class-weighted BCE).
     Evaluated on the HYGD test set and, without adaptation, on ORIGA and PAPILA.
     The ResNet50 fold-0 member is evaluated on the same images for a paired comparison
     (DeLong; for the CNN the standard external preprocessing with colour matching).
  B  Few-shot. Starting from the RETFound weights, trained on each PAPILA calibration
     draw of step 07 (same seeds, same fixed evaluation set) with the step-07 settings
     (15 epochs, AdamW lr 5e-5, weight decay 1e-4, batch 8, class-weighted BCE).
     Evaluation-set predictions are saved for step 22.

Preprocessing for RETFound: crop to the fundus circle, 88% border mask, 224 px,
ImageNet normalization (as in step 20). Training augmentation: horizontal flip,
rotation up to 15 degrees, brightness/contrast. Flip TTA at inference.

Needs: RETFound weights (see step 20), steps 02 and 07.
Usage:
    python scripts/25_retfound_finetune.py [--weights PATH] [--part A|B|AB]
Time: about 1.5-2.5 h on a GTX 1050 Ti. Resumable for part B.
Outputs: results/revision/retfound_ft/{transfer.json, transfer_predictions.csv,
         fewshot_runs.csv, fewshot.json, preds/*.npy}
"""
import os
import sys
import copy
import glob
import json
import gc
import argparse
import importlib.util

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config
from hygd.common import mask_border, load_ensemble_member, find_threshold_for_sensitivity
from hygd.external import (crop_to_fundus_circle, compute_reference_color_stats, load_and_preprocess,
                           predict_one_model)
from hygd.stats import cluster_bootstrap, delong_test, binary_metrics, save_json

spec = importlib.util.spec_from_file_location("fp20", os.path.join(HERE, "20_foundation_probe.py"))
F20 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F20)

OUT = os.path.join(config.RESULTS_DIR, "revision", "retfound_ft")
SIZE = 224
N_TRAIN_BLOCKS = 2
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def log(msg):
    print(f"  [{msg}]", flush=True)


# ----------------------------------------------------------------------------- model
class PartialViT(nn.Module):
    """RETFound encoder; blocks before the last N run frozen under no_grad."""

    def __init__(self, weights, n_train=N_TRAIN_BLOCKS, dropout=0.3):
        super().__init__()
        vit = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0, global_pool="avg")
        try:                                   # memory-mapped: avoids a second 1.2 GB copy in RAM
            ck = torch.load(weights, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            ck = torch.load(weights, map_location="cpu", weights_only=False)
        sd = {k: v for k, v in ck.get("model", ck).items() if not k.startswith(("decoder", "mask_token", "head"))}
        msg = vit.load_state_dict(sd, strict=False)
        assert not [k for k in msg.missing_keys if not k.startswith("fc_norm")], msg.missing_keys[:5]
        del ck, sd
        gc.collect()
        self.vit, self.n_train = vit, n_train
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(vit.num_features, 1))
        for p in self.vit.parameters():
            p.requires_grad = False
        for blk in self.vit.blocks[-n_train:]:
            for p in blk.parameters():
                p.requires_grad = True
        for mod in [self.vit.norm, self.vit.fc_norm]:
            for p in mod.parameters():
                p.requires_grad = True

    def forward(self, x):
        v = self.vit
        with torch.no_grad():
            x = v.patch_embed(x)
            x = v._pos_embed(x)
            x = v.patch_drop(x)
            x = v.norm_pre(x)
            for blk in v.blocks[:-self.n_train]:
                x = blk(x)
        x = x.detach()
        for blk in v.blocks[-self.n_train:]:
            x = blk(x)
        x = v.norm(x)
        x = v.forward_head(x, pre_logits=True)
        return self.head(x)

    def train(self, mode=True):
        super().train(mode)
        for blk in self.vit.blocks[:-self.n_train]:   # frozen part stays deterministic
            blk.eval()
        return self


# ----------------------------------------------------------------------------- data
def load_224(path):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    img = mask_border(crop_to_fundus_circle(img), config.TRAIN["border_shrink_ratio"])
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def tf_train():
    return A.Compose([A.HorizontalFlip(p=0.5),
                      A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.5),
                      A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
                      A.Normalize(mean=MEAN, std=STD), ToTensorV2()])


def tf_eval():
    return A.Compose([A.Normalize(mean=MEAN, std=STD), ToTensorV2()])


class DS(Dataset):
    def __init__(self, imgs, y, tf):
        self.imgs, self.y, self.tf = imgs, list(y), tf

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.tf(image=self.imgs[i])["image"], torch.tensor(self.y[i], dtype=torch.float32)


@torch.no_grad()
def predict(model, imgs, device, bs=16):
    model.eval()
    out = []
    for x, _ in DataLoader(DS(imgs, [0] * len(imgs), tf_eval()), batch_size=bs, shuffle=False):
        x = x.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            p = torch.sigmoid(model(x).squeeze(1).float())
            p = (p + torch.sigmoid(model(torch.flip(x, dims=[-1])).squeeze(1).float())) / 2
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def train(model, imgs, y, device, epochs, lr, bs, val=None, patience=None):
    n_pos = int(np.sum(y)); n_neg = len(y) - n_pos
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1), device=device))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    loader = DataLoader(DS(imgs, y, tf_train()), batch_size=bs, shuffle=True, drop_last=len(imgs) > bs)
    best, best_state, wait, hist = -1, None, 0, []
    for ep in range(epochs):
        model.train()
        for x, yb in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = crit(model(x.to(device)).squeeze(1).float(), yb.to(device))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if val is not None:
            auc = roc_auc_score(val[1], predict(model, val[0], device))
            hist.append(auc)
            print(f"    epoch {ep:02d} val AUC {auc:.4f}", flush=True)
            if auc > best:
                best, wait = auc, 0
                trainable = {n for n, p in model.named_parameters() if p.requires_grad}
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k in trainable}
            else:
                wait += 1
                if wait >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    model.eval()
    return model, hist


def auc_ci(y, p, patients):
    d = pd.DataFrame({"label": y, "prob": p, "patient": patients})
    return float(roc_auc_score(y, p)), cluster_bootstrap(d, 0.5, config.EVAL["n_bootstrap"], config.EVAL["bootstrap_seed"])["auc"]


# ----------------------------------------------------------------------------- A
def part_a(weights, device):
    print("\nA. RETFound fine-tuned on HYGD (fold-0 split of seed 42), transfer without adaptation")
    D = F20.datasets()
    sp = pd.read_csv(os.path.join(config.RUNS[config.REFERENCE_SEED], "labels_with_splits.csv"))
    hy = D["hygd"].merge(sp[["Image Name", "fold"]], left_on="name", right_on="Image Name")
    log("loading and preprocessing images (HYGD, ORIGA, PAPILA)")
    imgs = {k: [load_224(p) for p in d["path"]] for k, d in [("origa", D["origa"]), ("papila", D["papila"])]}
    hy_imgs = [load_224(p) for p in hy["path"]]
    log(f"images ready: HYGD {len(hy_imgs)}, ORIGA {len(imgs['origa'])}, PAPILA {len(imgs['papila'])}")
    tr = ((hy["split"] == "dev") & (hy["fold"] != 0)).values
    va = ((hy["split"] == "dev") & (hy["fold"] == 0)).values
    te = (hy["split"] == "test").values
    torch.manual_seed(42); np.random.seed(42)
    log("building RETFound")
    model = PartialViT(weights).to(device)
    log(f"RETFound on {device}; trainable parameters "
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f} M; training")
    T = config.TRAIN
    model, hist = train(model, [hy_imgs[i] for i in np.where(tr)[0]], hy["label"].values[tr], device,
                        epochs=T["epochs"], lr=T["lr"], bs=T["batch_size"],
                        val=([hy_imgs[i] for i in np.where(va)[0]], hy["label"].values[va]), patience=T["patience"])
    p_val = predict(model, [hy_imgs[i] for i in np.where(va)[0]], device)
    thr = find_threshold_for_sensitivity(hy["label"].values[va], p_val, T["target_sensitivity"])
    preds = {"hygd_test": predict(model, [hy_imgs[i] for i in np.where(te)[0]], device),
             "origa": predict(model, imgs["origa"], device), "papila": predict(model, imgs["papila"], device)}

    # the matching CNN member (ResNet50 fold 0), standard pipeline
    run_dir = os.path.join(config.checkpoints_dir(config.REFERENCE_SEED), "resnet50_fold0")
    cnn, _, _, ck = load_ensemble_member(run_dir, T["dropout"], device)
    rm, rs, _ = compute_reference_color_stats(config.HYGD_IMAGES_DIR, config.EVAL["n_color_reference_samples"])
    from hygd.common import get_eval_transforms
    tfe = get_eval_transforms(ck["img_size"])

    def cnn_hygd(path):
        img = mask_border(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB), T["border_shrink_ratio"])
        return predict_one_model(cnn, tfe(image=img)["image"].unsqueeze(0), device, True)

    cnn_preds = {"hygd_test": np.array([cnn_hygd(p) for p in hy["path"].values[te]])}
    cnn_val = np.array([cnn_hygd(p) for p in hy["path"].values[va]])
    thr_cnn = find_threshold_for_sensitivity(hy["label"].values[va], cnn_val, T["target_sensitivity"])
    for k in ["origa", "papila"]:
        cnn_preds[k] = np.array([predict_one_model(cnn, load_and_preprocess(p, ck["img_size"], T["border_shrink_ratio"],
                                                                          rm, rs), device, True) for p in D[k]["path"]])
    out = {"n_train_blocks": N_TRAIN_BLOCKS, "best_val_auc": float(max(hist)), "epochs_run": len(hist),
           "threshold_fold0_sens95": thr, "threshold_fold0_sens95_cnn": thr_cnn,
           "resnet50_fold0_val_auc": float(roc_auc_score(hy["label"].values[va], cnn_val)),
           "retfound_ft": {}, "resnet50_fold0": {}, "delong_p": {}}
    rows = []
    for k, d in [("hygd_test", hy[te]), ("origa", D["origa"]), ("papila", D["papila"])]:
        y, pats = d["label"].values, d["patient"].values
        for name, P in [("retfound_ft", preds), ("resnet50_fold0", cnn_preds)]:
            a, ci = auc_ci(y, P[k], pats)
            t = thr if name == "retfound_ft" else thr_cnn
            out[name][k] = {"auc": a, "ci": ci, **{m: v for m, v in binary_metrics(y, P[k], t).items()
                                                   if m in ("sensitivity", "specificity")}}
        out["delong_p"][k] = delong_test(y, preds[k], cnn_preds[k])[2]
        rows.append(pd.DataFrame({"dataset": k, "name": d["name"].values, "patient": pats, "label": y,
                                  "prob_retfound_ft": preds[k], "prob_resnet50_fold0": cnn_preds[k]}))
        print(f"  {k:9s} RETFound-FT AUC {out['retfound_ft'][k]['auc']:.3f} "
              f"({out['retfound_ft'][k]['ci'][0]:.3f}-{out['retfound_ft'][k]['ci'][1]:.3f}) | "
              f"ResNet50 fold 0 {out['resnet50_fold0'][k]['auc']:.3f} | DeLong p {out['delong_p'][k]:.4f}")
    tp = hy[te].assign(prob=preds["hygd_test"]).groupby("patient").agg(label=("label", "first"), prob=("prob", "mean"))
    out["retfound_ft"]["hygd_test_patient_auc"] = float(roc_auc_score(tp["label"], tp["prob"]))
    pd.concat(rows).to_csv(os.path.join(OUT, "transfer_predictions.csv"), index=False)
    save_json(out, os.path.join(OUT, "transfer.json"))
    del model, cnn
    if device == "cuda":
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- B
def part_b(weights, device):
    print("\nB. RETFound fine-tuned on the PAPILA calibration draws of step 07")
    cfg = config.ADAPTATION
    D = F20.datasets()
    pp = D["papila"]
    imgs = [load_224(p) for p in pp["path"]]
    pat = pp.groupby("patient")["label"].max().reset_index()
    pool, evp = train_test_split(pat, test_size=cfg["eval_fraction"], stratify=pat["label"], random_state=cfg["seed"])
    ev_i = np.where(pp["patient"].isin(evp["patient"]).values)[0]
    ev_y = pp["label"].values[ev_i]
    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    pp.iloc[ev_i][["name", "patient", "label"]].to_csv(os.path.join(OUT, "preds", "eval_set.csv"), index=False)
    base = PartialViT(weights)
    rows = []
    for frac in cfg["calib_fractions"]:
        n_cal = int(round(frac * len(pat)))
        for r in range(cfg["n_repeats"]):
            seed = cfg["seed"] + 1000 * r + int(frac * 100)
            f = os.path.join(OUT, "preds", f"retfound_ft__f{int(frac * 100)}_r{r}.npy")
            cal_pat = pool if n_cal >= len(pool) else train_test_split(pool, train_size=n_cal, stratify=pool["label"],
                                                                      random_state=seed)[0]
            if not os.path.exists(f):
                cal_i = np.where(pp["patient"].isin(cal_pat["patient"]).values)[0]
                torch.manual_seed(seed); np.random.seed(seed)
                model = copy.deepcopy(base).to(device)
                train(model, [imgs[i] for i in cal_i], pp["label"].values[cal_i], device,
                      epochs=cfg["ft_epochs"], lr=cfg["ft_lr"], bs=cfg["ft_batch_size"])
                np.save(f, predict(model, [imgs[i] for i in ev_i], device))
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            p = np.load(f)
            rows.append({"fraction": frac, "repeat": r, "n_cal_patients": len(cal_pat), "auc": roc_auc_score(ev_y, p)})
            print(f"  frac {frac:.2f} rep {r}  AUC {rows[-1]['auc']:.4f}")
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT, "fewshot_runs.csv"), index=False)
    summ = runs.groupby("fraction")["auc"].agg(["mean", "std"]).reset_index()
    for _, s in summ.iterrows():
        print(f"  RETFound-FT {s['fraction'] * 100:3.0f}%  AUC {s['mean']:.3f} ± {s['std']:.3f}")
    save_json({"summary": summ.to_dict("records"), "n_train_blocks": N_TRAIN_BLOCKS},
              os.path.join(OUT, "fewshot.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--part", default="AB")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")
    weights = F20.find_retfound_weights(args.weights)
    if "A" in args.part.upper():
        part_a(weights, device)
    if "B" in args.part.upper():
        part_b(weights, device)
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
