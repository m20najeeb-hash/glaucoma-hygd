"""
03_multiseed_summary.py -- Table 2: test-set performance across the three seeds.

Reads results/internal/seed<seed>/metrics.json written by 02_evaluate_internal.py
for every seed in config.RUNS and reports mean +/- SD (sample SD, ddof=1).

Usage:
    python scripts/03_multiseed_summary.py
Output: results/table2_multiseed.json
"""
import os
import sys
import json

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.stats import save_json


def main():
    seeds = sorted(config.RUNS)
    per_seed = {}
    for s in seeds:
        path = os.path.join(config.RESULTS_DIR, "internal", f"seed{s}", "metrics.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing -- run: python scripts/02_evaluate_internal.py --seed {s}")
        with open(path) as f:
            per_seed[s] = json.load(f)

    table = {"seeds": seeds, "n_test_images": [per_seed[s]["n_test_images"] for s in seeds], "metrics": {}}
    print(f"{'Metric':10s} {'Level':8s} " + " ".join(f"{'seed '+str(s):>10s}" for s in seeds) + "   mean ± SD")
    for metric in ["auc", "accuracy", "mcc", "sensitivity", "specificity"]:
        for level, key in [("image", "test_image_level"), ("patient", "test_patient_level")]:
            vals = [per_seed[s][key][metric] for s in seeds]
            entry = {"values": vals, "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
            table["metrics"][f"{metric}_{level}"] = entry
            print(f"{metric:10s} {level:8s} " + " ".join(f"{v:10.4f}" for v in vals)
                  + f"   {entry['mean']:.4f} ± {entry['sd']:.4f}")
    save_json(table, os.path.join(config.RESULTS_DIR, "table2_multiseed.json"))
    print(f"\nSaved -> {os.path.join(config.RESULTS_DIR, 'table2_multiseed.json')}")


if __name__ == "__main__":
    main()
