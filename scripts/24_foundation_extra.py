"""
24_foundation_extra.py -- more frozen-feature baselines: DINOv2 and a supervised ViT-L (revision 2).

Extends step 20 with two general-purpose transformer encoders of the same size as RETFound:
  dinov2_vitl14   DINOv2 ViT-L/14 (self-supervised, LVD-142M natural images), 224 px
  vit_l_in21k     ViT-L/16, supervised ImageNet-21k -> ImageNet-1k, 224 px
Both use average-pooled patch tokens, exactly like the RETFound probe.

Runs the same two experiments as step 20 for ALL encoders (step 20's cached features
are reused, so only the two new encoders are extracted):
  A  probe trained on the HYGD development set -> HYGD test, ORIGA, PAPILA (no adaptation)
  B  few-shot probe on the PAPILA calibration draws -> fixed evaluation set
and additionally saves the evaluation-set predictions of every probe, so that step 22 can
bootstrap over evaluation patients.

Weights are downloaded by timm from Hugging Face on first use (about 1.2 GB each).
Needs: step 20 (features cached in results/revision/foundation_probe/).
Usage:
    python scripts/24_foundation_extra.py
Time: about 15-25 min on a GTX 1050 Ti.
Outputs: results/revision/foundation_probe/{features_dinov2_vitl14.npz, features_vit_l_in21k.npz,
         transfer_all.json, fewshot_runs_all.csv, fewshot_all.json, fewshot_preds/*.npy}
"""
import os
import sys
import importlib.util

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import timm
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config
from hygd.stats import save_json

spec = importlib.util.spec_from_file_location("fp20", os.path.join(HERE, "20_foundation_probe.py"))
F20 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F20)

OUT = F20.OUT
NEW = {"dinov2_vitl14": "vit_large_patch14_dinov2.lvd142m",
       "vit_l_in21k": "vit_large_patch16_224.augreg_in21k_ft_in1k"}
ALL = ["retfound", "dinov2_vitl14", "vit_l_in21k", "imagenet_r50", "hygd_r50"]


def build_timm_vit(name, device):
    # Build with the default pooling so the pretrained final norm loads, then switch to
    # average pooling of the (normed) patch tokens, as in the RETFound probe.
    model = timm.create_model(name, pretrained=True, num_classes=0, img_size=224)
    model.reset_classifier(0, global_pool="avg")
    if device == "cuda":
        model = model.half()
        torch.cuda.empty_cache()
    return model.to(device).eval(), 224


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")
    D = F20.datasets()
    F = {}
    for enc in ALL:
        cache = os.path.join(OUT, f"features_{enc}.npz")
        if not os.path.exists(cache):
            assert enc in NEW, f"{cache} missing: run scripts/20_foundation_probe.py first"
            model, size = build_timm_vit(NEW[enc], device)
            feats = {}
            for k, d in D.items():
                print(f"  {enc} / {k}: extracting")
                feats[k] = F20.extract(model, size, list(d["path"]), device)
            np.savez(cache, **feats)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        z = np.load(cache, allow_pickle=True)
        F[enc] = {k: z[k] for k in D}

    nb, bs = config.EVAL["n_bootstrap"], config.EVAL["bootstrap_seed"]
    hy = D["hygd"]
    dev, test = (hy["split"] == "dev").values, (hy["split"] == "test").values
    transfer = {}
    print("\nA. Probe trained on the HYGD development set")
    for enc in ALL:
        X = F[enc]["hygd"]
        m, c = F20.fit_probe(X[dev], hy["label"].values[dev], hy["patient"].values[dev])
        r = {"C": c}
        p = m.predict_proba(X[test])[:, 1]
        r["hygd_test_image_auc"], r["hygd_test_image_ci"] = F20.auc_ci(hy[test], p, nb, bs)
        for ext in ["origa", "papila"]:
            r[f"{ext}_auc"], r[f"{ext}_ci"] = F20.auc_ci(D[ext], m.predict_proba(F[enc][ext])[:, 1], nb, bs)
        transfer[enc] = r
        print(f"  {enc:14s} HYGD test {r['hygd_test_image_auc']:.3f} | ORIGA {r['origa_auc']:.3f} "
              f"({r['origa_ci'][0]:.3f}-{r['origa_ci'][1]:.3f}) | PAPILA {r['papila_auc']:.3f} "
              f"({r['papila_ci'][0]:.3f}-{r['papila_ci'][1]:.3f})")
    save_json(transfer, os.path.join(OUT, "transfer_all.json"))

    cfg = config.ADAPTATION
    pp = D["papila"]
    pat = pp.groupby("patient")["label"].max().reset_index()
    pool, evp = train_test_split(pat, test_size=cfg["eval_fraction"], stratify=pat["label"], random_state=cfg["seed"])
    ev_m = pp["patient"].isin(evp["patient"]).values
    os.makedirs(os.path.join(OUT, "fewshot_preds"), exist_ok=True)
    pp[ev_m][["name", "patient", "label"]].to_csv(os.path.join(OUT, "fewshot_preds", "eval_set.csv"), index=False)
    rows = []
    print(f"\nB. Few-shot linear probe on PAPILA (eval set {ev_m.sum()} eyes)")
    for frac in cfg["calib_fractions"]:
        n_cal = int(round(frac * len(pat)))
        for r in range(cfg["n_repeats"]):
            seed = cfg["seed"] + 1000 * r + int(frac * 100)
            cal_pat = pool if n_cal >= len(pool) else train_test_split(pool, train_size=n_cal, stratify=pool["label"],
                                                                      random_state=seed)[0]
            cal_m = pp["patient"].isin(cal_pat["patient"]).values
            for enc in ALL:
                X = F[enc]["papila"]
                m, c = F20.fit_probe(X[cal_m], pp["label"].values[cal_m], pp["patient"].values[cal_m], seed=seed)
                p = m.predict_proba(X[ev_m])[:, 1]
                np.save(os.path.join(OUT, "fewshot_preds", f"{enc}__f{int(frac * 100)}_r{r}.npy"), p)
                rows.append({"fraction": frac, "repeat": r, "n_cal_patients": len(cal_pat), "encoder": enc,
                             "C": c, "auc": roc_auc_score(pp["label"].values[ev_m], p)})
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT, "fewshot_runs_all.csv"), index=False)
    summ = runs.groupby(["encoder", "fraction"])["auc"].agg(["mean", "std"]).reset_index()
    for _, s in summ.iterrows():
        print(f"  {s['encoder']:14s} {s['fraction'] * 100:3.0f}%  AUC {s['mean']:.3f} ± {s['std']:.3f}")
    piv = runs.pivot_table(index=["fraction", "repeat"], columns="encoder", values="auc")
    paired = {}
    for a, b in [("retfound", "dinov2_vitl14"), ("retfound", "vit_l_in21k"), ("dinov2_vitl14", "imagenet_r50")]:
        d = piv[a] - piv[b]
        paired[f"{a}_minus_{b}"] = {"mean_delta_auc": float(d.mean()), "n_higher": int((d > 0).sum()), "n": int(len(d))}
        print(f"  {a} - {b}: mean dAUC {d.mean():+.3f}, higher in {(d > 0).sum()}/{len(d)}")
    save_json({"summary": summ.to_dict("records"), "paired": paired}, os.path.join(OUT, "fewshot_all.json"))
    print(f"\nSaved -> {OUT}  (paired statistics: scripts/22_fewshot_stats.py)")


if __name__ == "__main__":
    main()
