"""
04_ablation.py -- Table 3a (ensemble composition) and Table 3b (Mixup / domain randomisation).

Part A (default, no GPU needed): ensemble-composition ablation on the seed-42 test
set, computed from results/internal/seed42/test_predictions_per_model.csv
(written by 02_evaluate_internal.py). Paired DeLong tests and patient-clustered
bootstrap tests of the AUC differences.

Part B (--retrain, GPU, ~1-2 h): retrains four single-fold ResNet50 variants
(baseline, +Mixup, +domain randomisation, +both) as in delong_significance.py
and runs paired DeLong tests. Retraining is stochastic, so AUCs vary by about
+/-0.01 between runs (the paper reports the range over two retrainings).
Note: these variants use class-weighted BCE (not focal loss), 20 epochs and
patience 6, exactly as in the original ablation script.

Usage:
    python scripts/04_ablation.py              # Part A
    python scripts/04_ablation.py --retrain    # Part A + Part B
Outputs: results/ablation/
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.stats import delong_test, cluster_bootstrap_auc_diff, save_json


def part_a(out_dir):
    path = os.path.join(config.RESULTS_DIR, "internal", f"seed{config.REFERENCE_SEED}", "test_predictions_per_model.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing -- run scripts/02_evaluate_internal.py first")
    p = pd.read_csv(path)
    names = [c for c in p.columns if "_fold" in c]
    rn = sorted(n for n in names if n.startswith("resnet"))
    ef = sorted(n for n in names if n.startswith("efficientnet"))
    p["single_resnet50"] = p[[n for n in rn if n.endswith("_fold0")][0]]
    p["single_effb3"] = p[[n for n in ef if n.endswith("_fold0")][0]]
    p["resnet50_ens"] = p[rn].mean(axis=1)
    p["effb3_ens"] = p[ef].mean(axis=1)
    configs = [("Single ResNet50 (fold 0)", "single_resnet50", 1),
               ("Single EfficientNet-B3 (fold 0)", "single_effb3", 1),
               ("ResNet50 ensemble (5 folds)", "resnet50_ens", len(rn)),
               ("EfficientNet-B3 ensemble (5 folds)", "effb3_ens", len(ef)),
               ("Full ensemble (10 models)", "ensemble", len(names))]
    rows = []
    print("Table 3a -- ensemble composition (seed-42 test set, threshold 0.5)")
    for label, col, n in configs:
        auc = roc_auc_score(p["label"], p[col])
        acc = accuracy_score(p["label"], (p[col] >= 0.5).astype(int))
        rows.append({"configuration": label, "key": col, "n_models": n, "auc": float(auc), "accuracy_at_0.5": float(acc)})
        print(f"  {label:38s} AUC={auc:.4f}  acc@0.5={acc:.4f}")
    comps = [("single_resnet50", "ensemble"), ("single_effb3", "ensemble"), ("resnet50_ens", "effb3_ens"),
             ("resnet50_ens", "ensemble"), ("effb3_ens", "ensemble")]
    tests = []
    ev = config.EVAL
    for a, b in comps:
        auc_a, auc_b, p_dl = delong_test(p["label"], p[a], p[b])
        ci, p_cb = cluster_bootstrap_auc_diff(p, a, b, ev["n_bootstrap"], ev["bootstrap_seed"])
        tests.append({"a": a, "b": b, "auc_a": auc_a, "auc_b": auc_b, "delong_p": p_dl,
                      "cluster_diff_ci": ci, "cluster_p": p_cb})
        print(f"  {a:16s} vs {b:10s}: DeLong p={p_dl:.3f}  clustered diff CI {ci[0]:+.4f}..{ci[1]:+.4f} p={p_cb:.3f}")
    res = {"configs": rows, "tests": tests}
    save_json(res, os.path.join(out_dir, "table3a_composition.json"))
    return res


def part_b(out_dir):
    import torch
    from hygd.ablation_retrain import train_and_predict
    cfg = dict(config.ABLATION_RETRAIN)
    cfg.update({"ablation_fold": cfg["fold"], "images_dir": config.HYGD_IMAGES_DIR,
                "img_size": config.TRAIN["img_size"], "batch_size": config.TRAIN["batch_size"],
                "num_workers": config.TRAIN["num_workers"], "use_tta": True, "dropout": config.TRAIN["dropout"],
                "border_shrink_ratio": config.TRAIN["border_shrink_ratio"]})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(os.path.join(config.run_dir(config.REFERENCE_SEED), "labels_with_splits.csv"))
    variants = {"baseline_no_mixup_no_dr": (False, False), "mixup_only": (True, False),
                "domain_rand_only": (False, True), "mixup_plus_domain_rand": (True, True)}
    preds = {}
    for name, (mix, dr) in variants.items():
        preds[name] = train_and_predict(cfg, df, mix, dr, device, name)
    rows = []
    for name, d in preds.items():
        rows.append({"variant": name, "auc": float(roc_auc_score(d["labels"], d["probs"])),
                     "accuracy_at_0.5": float(accuracy_score(d["labels"], (d["probs"] >= 0.5).astype(int)))})
    tests = []
    for a, b in [("baseline_no_mixup_no_dr", "mixup_only"), ("baseline_no_mixup_no_dr", "domain_rand_only"),
                 ("domain_rand_only", "mixup_plus_domain_rand")]:
        assert preds[a]["names"] == preds[b]["names"]
        auc_a, auc_b, p = delong_test(preds[a]["labels"], preds[a]["probs"], preds[b]["probs"])
        tests.append({"a": a, "b": b, "auc_a": auc_a, "auc_b": auc_b, "delong_p": p})
        print(f"  {a} vs {b}: AUC {auc_a:.4f} vs {auc_b:.4f}, DeLong p={p:.3f}")
    raw = {k: {"labels": v["labels"].tolist(), "probs": v["probs"].tolist(), "names": v["names"]} for k, v in preds.items()}
    save_json(raw, os.path.join(out_dir, "table3b_raw_predictions.json"))
    res = {"variants": rows, "tests": tests}
    save_json(res, os.path.join(out_dir, "table3b_mixup_domainrand.json"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="also run Part B (Table 3b, needs GPU)")
    args = ap.parse_args()
    out_dir = os.path.join(config.RESULTS_DIR, "ablation")
    os.makedirs(out_dir, exist_ok=True)
    part_a(out_dir)
    if args.retrain:
        part_b(out_dir)


if __name__ == "__main__":
    main()
