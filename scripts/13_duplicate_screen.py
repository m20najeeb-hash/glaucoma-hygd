"""
13_duplicate_screen.py -- exact and near-duplicate images in HYGD (revision, reviewer item M1).

Why: a patient-level split prevents leakage only if every copy of an image carries
the same patient ID. A third-party analysis reported exact duplicates linking
different patient IDs, so this script checks all 747 images.

Method
  1. Exact duplicates: MD5 of the file bytes and MD5 of the decoded pixels.
  2. Near duplicates: Pearson correlation of border-masked 64x64 grey thumbnails for
     all 278,631 pairs, plus 64-bit difference and average hashes. A pair is a near
     duplicate if correlation >= CORR_MIN and a hash distance <= HASH_MAX. The closest
     cross-patient pairs are drawn regardless, for visual confirmation.
  3. Each pair is classified as same-patient or cross-patient, and, for every seed,
     whether it crosses the dev/test boundary (leakage) or two dev folds.
  4. Sensitivity analysis: test metrics recomputed after removing every test image
     that has a cross-patient duplicate in the development set.

Needs: Labels.csv + HYGD images; results/internal/seed*/ (from 02) for step 4.
Usage:
    python scripts/13_duplicate_screen.py
Outputs: results/revision/duplicates/duplicate_pairs.csv, duplicates.json,
         duplicate_candidates.png (thumbnails of the closest cross-patient pairs)
"""
import os
import sys
import json
import hashlib
import itertools

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.stats import binary_metrics, save_json

CORR_KEEP = 0.99   # pairs with thumbnail correlation >= this are listed in duplicate_pairs.csv
CORR_MIN = 0.999   # near duplicate if correlation >= this AND a hash distance <= HASH_MAX
HASH_MAX = 2       # Hamming distance (of 64 bits) on dHash or aHash
# Fundus photographs are globally similar (median thumbnail correlation ~0.86 between different
# eyes; 99th percentile ~0.98), so looser thresholds flag thousands of different eyes. Visual
# inspection of the closest pairs showed that only pairs at r > 0.999 were the same photograph.
N_SHOW = 12        # cross-patient pairs drawn in the thumbnail sheet


def load_grey(path, size, shrink=0.88):
    im = Image.open(path).convert("L")
    a = np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.float32)
    yy, xx = np.mgrid[:size, :size]
    r = (size / 2) * shrink
    a[(yy - size / 2 + 0.5) ** 2 + (xx - size / 2 + 0.5) ** 2 > r * r] = 0
    return a


def dhash(path):
    a = np.asarray(Image.fromarray(load_grey(path, 64).astype(np.uint8)).resize((9, 8), Image.BILINEAR),
                   dtype=np.float32)
    return (a[:, 1:] > a[:, :-1]).flatten()


def ahash(path):
    a = np.asarray(Image.fromarray(load_grey(path, 64).astype(np.uint8)).resize((8, 8), Image.BILINEAR),
                   dtype=np.float32)
    return (a > a.mean()).flatten()


def main():
    out_dir = os.path.join(config.RESULTS_DIR, "revision", "duplicates")
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(config.HYGD_LABELS_CSV)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    paths = [os.path.join(config.HYGD_IMAGES_DIR, n) for n in df["Image Name"]]

    print(f"Hashing {len(df)} images ...")
    file_md5, pix_md5, dh, ah, thumbs = [], [], [], [], []
    for i, p in enumerate(paths):
        with open(p, "rb") as f:
            file_md5.append(hashlib.md5(f.read()).hexdigest())
        pix_md5.append(hashlib.md5(np.asarray(Image.open(p).convert("RGB")).tobytes()).hexdigest())
        dh.append(dhash(p)); ah.append(ahash(p))
        t = load_grey(p, 64).flatten()
        thumbs.append((t - t.mean()) / (t.std() + 1e-6))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(df)}")
    dh, ah, thumbs = np.array(dh), np.array(ah), np.array(thumbs)

    n = len(df)
    C = thumbs @ thumbs.T / thumbs.shape[1]          # Pearson correlation of all thumbnail pairs
    iu, ju = np.triu_indices(n, k=1)
    corr_all = C[iu, ju]
    rows = []
    for i, j, corr in zip(iu, ju, corr_all):
        exact_file = file_md5[i] == file_md5[j]
        exact_pix = pix_md5[i] == pix_md5[j]
        if not (exact_file or exact_pix or corr >= CORR_KEEP):
            continue
        rows.append({"image_a": df.at[i, "Image Name"], "image_b": df.at[j, "Image Name"],
                     "patient_a": int(df.at[i, "Patient"]), "patient_b": int(df.at[j, "Patient"]),
                     "label_a": df.at[i, "Label"], "label_b": df.at[j, "Label"],
                     "exact_file": exact_file, "exact_pixels": exact_pix,
                     "dhash_dist": int((dh[i] != dh[j]).sum()), "ahash_dist": int((ah[i] != ah[j]).sum()),
                     "thumb_corr": float(corr)})
    cross = df["Patient"].values[iu] != df["Patient"].values[ju]
    top_cross = np.argsort(-np.where(cross, corr_all, -np.inf))[:N_SHOW]
    closest_cross = [{"image_a": df.at[iu[k], "Image Name"], "image_b": df.at[ju[k], "Image Name"],
                      "label_a": df.at[iu[k], "Label"], "label_b": df.at[ju[k], "Label"],
                      "thumb_corr": float(corr_all[k]), "dhash_dist": int((dh[iu[k]] != dh[ju[k]]).sum())}
                     for k in top_cross]
    pairs = pd.DataFrame(rows, columns=["image_a", "image_b", "patient_a", "patient_b", "label_a", "label_b",
                                        "exact_file", "exact_pixels", "dhash_dist", "ahash_dist", "thumb_corr"])
    pairs["near_duplicate"] = pairs["exact_file"] | pairs["exact_pixels"] | ((pairs["thumb_corr"] >= CORR_MIN) & ((pairs["dhash_dist"] <= HASH_MAX) | (pairs["ahash_dist"] <= HASH_MAX)))
    pairs["cross_patient"] = pairs["patient_a"] != pairs["patient_b"]
    pairs["label_conflict"] = pairs["label_a"] != pairs["label_b"]

    # ---- split membership per seed
    for seed, rd in config.RUNS.items():
        sp = os.path.join(rd, "labels_with_splits.csv")
        if not os.path.exists(sp):
            continue
        s = pd.read_csv(sp).set_index("Image Name")
        sa, sb = s.loc[pairs["image_a"], "split"].values, s.loc[pairs["image_b"], "split"].values
        fa, fb = s.loc[pairs["image_a"], "fold"].values, s.loc[pairs["image_b"], "fold"].values
        pairs[f"crosses_dev_test_seed{seed}"] = sa != sb
        pairs[f"crosses_folds_seed{seed}"] = (sa == "dev") & (sb == "dev") & (fa != fb)
    pairs = pairs.sort_values("thumb_corr", ascending=False)
    pairs.to_csv(os.path.join(out_dir, "duplicate_pairs.csv"), index=False)

    nd = pairs[pairs["near_duplicate"]]
    summary = {
        "n_images": int(n), "hash_max": HASH_MAX, "corr_min": CORR_MIN,
        "corr_keep": CORR_KEEP, "n_pairs_listed": int(len(pairs)),
        "thumb_corr_all_pairs_percentiles": {q: float(np.percentile(corr_all, q)) for q in (50, 99, 99.9)},
        "closest_cross_patient_pairs": closest_cross,
        "n_exact_file_pairs": int(pairs["exact_file"].sum()),
        "n_exact_pixel_pairs": int(pairs["exact_pixels"].sum()),
        "n_near_duplicate_pairs": int(len(nd)),
        "n_near_duplicate_same_patient": int((~nd["cross_patient"]).sum()),
        "n_near_duplicate_cross_patient": int(nd["cross_patient"].sum()),
        "n_cross_patient_label_conflict": int((nd["cross_patient"] & nd["label_conflict"]).sum()),
        "n_images_in_cross_patient_pairs": int(len(set(nd[nd["cross_patient"]]["image_a"])
                                                   | set(nd[nd["cross_patient"]]["image_b"]))),
        "per_seed": {},
    }
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_seed", "closest_cross_patient_pairs")}, indent=2))

    # ---- leakage and sensitivity analysis per seed
    for seed, rd in config.RUNS.items():
        col = f"crosses_dev_test_seed{seed}"
        if col not in pairs:
            continue
        leak = nd[nd[col]]
        entry = {"near_duplicate_pairs_crossing_dev_test": int(len(leak)),
                 "of_which_cross_patient": int(leak["cross_patient"].sum()),
                 "near_duplicate_pairs_crossing_folds": int(nd[f"crosses_folds_seed{seed}"].sum())}
        idir = os.path.join(config.RESULTS_DIR, "internal", f"seed{seed}")
        tp = os.path.join(idir, "test_predictions_image_level.csv")
        if os.path.exists(tp) and len(leak):
            s = pd.read_csv(os.path.join(rd, "labels_with_splits.csv")).set_index("Image Name")
            test_imgs = set(s.index[s["split"] == "test"])
            flagged = set(leak["image_a"]).union(leak["image_b"]) & test_imgs
            with open(os.path.join(idir, "metrics.json")) as f:
                m = json.load(f)
            ti = pd.read_csv(tp)
            kept = ti[~ti["image_name"].isin(flagged)]
            tpat = kept.groupby("patient", as_index=False).agg(label=("label", "first"), prob=("prob", "mean"))
            entry.update({
                "test_images_removed": int(len(flagged)),
                "image_level_all": binary_metrics(ti["label"], ti["prob"], m["calibrated_image_threshold"]),
                "image_level_without_duplicates": binary_metrics(kept["label"], kept["prob"], m["calibrated_image_threshold"]),
                "patient_level_without_duplicates": binary_metrics(tpat["label"], tpat["prob"], m["calibrated_patient_threshold"]),
            })
        summary["per_seed"][str(seed)] = entry
        print(f"seed {seed}: {entry.get('near_duplicate_pairs_crossing_dev_test')} near-duplicate pairs cross dev/test "
              f"({entry.get('of_which_cross_patient')} cross-patient)")
        if "image_level_without_duplicates" in entry:
            a, b = entry["image_level_all"]["auc"], entry["image_level_without_duplicates"]["auc"]
            print(f"   test image AUC {a:.4f} -> {b:.4f} after removing {entry['test_images_removed']} images")
    save_json(summary, os.path.join(out_dir, "duplicates.json"))

    # ---- thumbnail sheet of the closest cross-patient pairs, for visual confirmation
    show = pd.DataFrame(closest_cross)
    if len(show):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(show), 2, figsize=(4.4, 2.2 * len(show)))
        axes = np.atleast_2d(axes)
        for r, (_, row) in enumerate(show.iterrows()):
            for c, key in enumerate(["a", "b"]):
                ax = axes[r, c]
                ax.imshow(Image.open(os.path.join(config.HYGD_IMAGES_DIR, row[f"image_{key}"])).convert("RGB").resize((256, 256)))
                ax.set_title(f"{row[f'image_{key}']} ({row[f'label_{key}']})", fontsize=7)
                ax.axis("off")
            axes[r, 0].text(-0.05, 0.5, f"r={row['thumb_corr']:.3f}\ndH={row['dhash_dist']}", fontsize=7,
                            transform=axes[r, 0].transAxes, ha="right", va="center")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "duplicate_candidates.png"), dpi=150)
        plt.close(fig)
    print(f"Saved -> {out_dir}")


if __name__ == "__main__":
    main()
