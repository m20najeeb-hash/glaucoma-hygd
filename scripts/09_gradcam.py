"""
09_gradcam.py -- Grad-CAM maps for the final ensemble (Section 4.5, Fig. 1).

Code from final_checks.py (part F). The CAM model is the ensemble member with the
highest validation AUC; TP/TN/FP/FN categories come from the full 10-model
ensemble at the calibrated image-level threshold. For every selected image, maps
are drawn for the predicted class and for the true class (positive or negated logit).

Needs: 02_evaluate_internal.py (seed 42).
Usage:
    python scripts/09_gradcam.py
Outputs: results/gradcam/<category>_<image>.png and results/gradcam/selection.json
"""
import os
import sys
import glob
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import albumentations as A
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.common import load_ensemble_member, mask_border, get_eval_transforms
from hygd.stats import save_json

N_PER_CATEGORY = 4   # TP and TN; all FP and FN are drawn


class SignedLogit:
    """+logit = evidence for GON+, -logit = evidence for GON-."""
    def __init__(self, sign):
        self.sign = sign

    def __call__(self, out):
        return self.sign * out.sum()


def main():
    tr = config.TRAIN
    out_dir = os.path.join(config.RESULTS_DIR, "gradcam")
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    idir = os.path.join(config.RESULTS_DIR, "internal", f"seed{config.REFERENCE_SEED}")
    with open(os.path.join(idir, "metrics.json")) as f:
        thr = json.load(f)["calibrated_image_threshold"]
    preds = pd.read_csv(os.path.join(idir, "test_predictions_per_model.csv"))

    # CAM model = member with the highest validation AUC
    best, best_auc = None, -1
    for rd in sorted(glob.glob(os.path.join(config.checkpoints_dir(config.REFERENCE_SEED), "*_fold*"))):
        auc = float(torch.load(os.path.join(rd, "best_model.pt"), map_location="cpu").get("val_auc", -1))
        if auc > best_auc:
            best, best_auc = rd, auc
    model, _, backbone, ckpt = load_ensemble_member(best, tr["dropout"], device)
    net = model[0]
    layer = net.layer4[-1] if backbone.startswith("resnet") else net.blocks[-1]
    img_size = ckpt["img_size"]
    print(f"CAM model: {os.path.basename(best)} (val AUC {best_auc:.4f}); threshold {thr:.4f}")

    d = preds[["image_name", "patient", "label", "ensemble"]].copy()
    d["pred"] = (d["ensemble"] >= thr).astype(int)
    d["conf"] = (d["ensemble"] - thr).abs()
    geom = A.Compose([A.LongestMaxSize(max_size=img_size),
                      A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, fill=0)])
    tf = get_eval_transforms(img_size)
    cam = GradCAM(model=model, target_layers=[layer])
    rows = []
    for cat, (lab, pr) in {"TP": (1, 1), "TN": (0, 0), "FP": (0, 1), "FN": (1, 0)}.items():
        sub = d[(d["label"] == lab) & (d["pred"] == pr)].sort_values("conf", ascending=False)
        n = len(sub) if cat in ("FP", "FN") else min(N_PER_CATEGORY, len(sub))
        print(f"  {cat}: {len(sub)} in test set, drawing {n}")
        for _, r in sub.head(n).iterrows():
            img = cv2.cvtColor(cv2.imread(os.path.join(config.HYGD_IMAGES_DIR, r["image_name"])), cv2.COLOR_BGR2RGB)
            img = mask_border(img, tr["border_shrink_ratio"])
            rgb = geom(image=img)["image"].astype(np.float32) / 255.0
            x = tf(image=img)["image"].unsqueeze(0).to(device)
            maps = {}
            for cls, sign in [("pred", 1 if pr == 1 else -1), ("true", 1 if lab == 1 else -1)]:
                g = cam(input_tensor=x, targets=[SignedLogit(sign)])[0]
                maps[cls] = show_cam_on_image(rgb, g, use_rgb=True)
            stem = f"{cat}_{os.path.splitext(r['image_name'])[0]}"
            for k in ("pred", "true"):
                cv2.imwrite(os.path.join(out_dir, f"{stem}_{k}.png"), cv2.cvtColor(maps[k], cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(out_dir, f"{stem}_input.png"), cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
            ax[0].imshow(rgb); ax[0].set_title(f"{r['image_name']}  ({cat})")
            ax[1].imshow(maps["pred"]); ax[1].set_title(f"Predicted: {'GON+' if pr else 'GON-'}  p={r['ensemble']:.3f}")
            ax[2].imshow(maps["true"]); ax[2].set_title(f"True: {'GON+' if lab else 'GON-'}")
            for a in ax:
                a.axis("off")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"{stem}.png"), dpi=120)
            plt.close(fig)
            rows.append({"category": cat, "image": r["image_name"], "patient": int(r["patient"]),
                         "ensemble_prob": float(r["ensemble"]), "stem": stem})
    save_json({"cam_model": os.path.basename(best), "val_auc": best_auc, "threshold": thr, "images": rows},
              os.path.join(out_dir, "selection.json"))
    print(f"Done -> {out_dir}")


if __name__ == "__main__":
    main()
