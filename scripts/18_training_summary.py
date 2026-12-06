"""
18_training_summary.py -- training details for the Methods (revision, reviewer item M9).
Reads the saved checkpoints and history.json files; no training, no GPU needed.

Reports, per seed and backbone: best epoch, epochs run before early stopping, best
validation AUC, total and trainable parameter counts (as frozen in hygd.common.build_model),
plus software versions and the GPU name.

Usage:
    python scripts/18_training_summary.py
Output: results/revision/training_summary.json
"""
import os
import sys
import json
import glob
import platform

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.common import build_model
from hygd.stats import save_json


def count(model):
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(tot), int(tr)


def main():
    out = {"per_seed": {}, "parameters": {}}
    for backbone in config.TRAIN["backbones"]:
        built = build_model(backbone, config.TRAIN["dropout"], pretrained=False)
        model = built[0] if isinstance(built, tuple) else built
        tot, tr = count(model)
        out["parameters"][backbone] = {"total": tot, "trainable": tr, "trainable_fraction": tr / tot}
        print(f"{backbone:16s} parameters: total {tot / 1e6:.2f} M, trainable {tr / 1e6:.2f} M ({100 * tr / tot:.0f}%)")
    for seed, rd in config.RUNS.items():
        rows = []
        for ck in sorted(glob.glob(os.path.join(rd, "checkpoints", "*", "best_model.pt"))):
            run = os.path.basename(os.path.dirname(ck))
            c = torch.load(ck, map_location="cpu")
            hist_p = os.path.join(os.path.dirname(ck), "history.json")
            n_ep = None
            if os.path.exists(hist_p):
                with open(hist_p) as f:
                    n_ep = len(json.load(f))
            rows.append({"run": run, "best_epoch": int(c.get("epoch", -1)) + 1, "epochs_run": n_ep,
                         "val_auc": float(c.get("val_auc", float("nan")))})
        out["per_seed"][str(seed)] = rows
        be = [r["best_epoch"] for r in rows]
        er = [r["epochs_run"] for r in rows if r["epochs_run"]]
        print(f"seed {seed}: {len(rows)} checkpoints; best epoch median {np.median(be):.0f} (range {min(be)}-{max(be)})"
              + (f"; epochs run median {np.median(er):.0f} (range {min(er)}-{max(er)})" if er else ""))
    out["software"] = {"python": platform.python_version(), "torch": torch.__version__,
                       "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    try:
        import timm, albumentations, sklearn
        out["software"].update({"timm": timm.__version__, "albumentations": albumentations.__version__,
                                "scikit-learn": sklearn.__version__})
    except Exception:
        pass
    print(out["software"])
    save_json(out, os.path.join(config.RESULTS_DIR, "revision", "training_summary.json"))


if __name__ == "__main__":
    main()
