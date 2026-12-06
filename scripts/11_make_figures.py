"""
11_make_figures.py -- publication figures (PNG at 300 dpi + vector PDF) from saved results.

  fig_study_design      study design / data flow (patients and images per split)
  fig_roc_internal      ROC: development OOF, test image level, test patient level
  fig_roc_external      ROC: PAPILA and ORIGA without adaptation, with expert CDR
  fig_confusion_test    test confusion matrices (image and patient level, calibrated thresholds)
  fig_gradcam           Grad-CAM panel: TP / TN / FP / FN (input, predicted class, true class)
  fig_adaptation        AUC vs calibration-set size by adaptation mode (Fig. 2)
  fig_reliability       reliability diagrams (Fig. 3)
  fig_width_vs_label    GON+ share by image width (shortcut evidence)

Each figure is skipped (with a message) if its inputs are missing.
Usage:
    python scripts/11_make_figures.py
Output: figures/
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Categorical palette (validated for colour-vision deficiency; markers/linestyles add a second cue)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
MARK = ["o", "s", "^", "D", "v", "P"]
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e5e5e2"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9.5, "legend.frameon": False})

R = config.RESULTS_DIR
IDIR = os.path.join(R, "internal", f"seed{config.REFERENCE_SEED}")


def save(fig, name):
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(config.FIGURES_DIR, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figures/{name}.png/.pdf")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def need(*paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(", ".join(missing))


# ---------------------------------------------------------------------
def fig_study_design():
    a = load_json(os.path.join(R, "dataset_audit.json"))
    h, s = a["hygd"], a["splits"][str(config.REFERENCE_SEED)]
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

    def box(x, y, w, hgt, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, hgt, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc="white", ec=color, lw=1.4))
        ax.text(x + w / 2, y + hgt - 2.2, title, ha="center", va="top", fontsize=8.5, weight="bold", color=INK)
        ax.text(x + w / 2, y + hgt - 6.6, body, ha="center", va="top", fontsize=7, color=INK, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))

    box(1, 30, 27, 17, "HYGD", f"{h['n_patients']} patients, {h['n_images']} images\n"
        f"GON+ {h['n_gon_pos']} / GON− {h['n_gon_neg']}\nexamination-based labels", C[0])
    box(36, 33, 28, 14, "Development set", f"{s['dev_patients']} patients, {s['dev_images']} images\n"
        "5-fold patient-grouped CV,\nResNet50 + EfficientNet-B3", C[0])
    box(36, 12, 28, 14, "Held-out test set", f"{s['test_patients']} patients, {s['test_images']} images\n"
        "10-model ensemble + TTA,\nOOF-calibrated thresholds", C[0])
    box(72, 33, 27, 14, "PAPILA (external dev.)", "244 patients, 488 eyes\nno adaptation; AdaBN;\nfew-shot; expert CDR", C[1])
    box(72, 12, 27, 14, "ORIGA (primary external)", "650 images\nno adaptation; AdaBN;\nexpert CDR", C[2])
    box(1, 6, 27, 17, "Repeated for seeds", "42 (reference), 123, 2024;\npatient-level split\nre-drawn per seed", MUTED)
    arrow(28.8, 40, 35.6, 40); arrow(28.8, 36, 35.6, 21); arrow(64.6, 40, 71.6, 40); arrow(64.6, 37, 71.6, 21)
    ax.text(68.1, 41, "frozen\nmodels", ha="center", va="bottom", fontsize=6.5, color=MUTED)
    save(fig, "fig_study_design")


def fig_roc_internal():
    need(os.path.join(IDIR, "test_predictions_image_level.csv"))
    fig, ax = plt.subplots(figsize=(3.6, 3.5))
    sets = [("oof_predictions_image_level.csv", "Development, OOF (image)"),
            ("test_predictions_image_level.csv", "Test (image)"),
            ("test_predictions_patient_level.csv", "Test (patient)")]
    for i, (f, lab) in enumerate(sets):
        p = os.path.join(IDIR, f)
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        fpr, tpr, _ = roc_curve(d["label"], d["prob"])
        ax.plot(fpr, tpr, color=C[i], lw=2, ls=["-", "-", "--"][i], label=f"{lab}, AUC {roc_auc_score(d['label'], d['prob']):.3f}")
    other = []
    for sd in sorted(config.RUNS):
        p = os.path.join(R, "internal", f"seed{sd}", "test_predictions_image_level.csv")
        if sd == config.REFERENCE_SEED or not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        fpr, tpr, _ = roc_curve(d["label"], d["prob"])
        other.append(f"{sd}: {roc_auc_score(d['label'], d['prob']):.3f}")
        ax.plot(fpr, tpr, color=MUTED, lw=1, alpha=0.6, ls=["-.", (0, (1, 1))][len(other) - 1])
    if other:
        ax.plot([], [], color=MUTED, lw=1, alpha=0.6, label="Test (image), seeds " + ", ".join(other))
    ax.plot([0, 1], [0, 1], ls=":", color=MUTED, lw=1)
    ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity"); ax.set_title("HYGD (reference seed 42)")
    ax.legend(loc="lower right", fontsize=7.5); style(ax)
    save(fig, "fig_roc_internal")


def fig_roc_external():
    x = os.path.join(R, "external")
    need(os.path.join(x, "papila_predictions.csv"), os.path.join(x, "origa_predictions.csv"))
    panels = [("PAPILA (per eye)", pd.read_csv(os.path.join(x, "papila_predictions.csv")),
               os.path.join(R, "revision", "papila_cdr", "papila_cdr_values.csv")),
              ("ORIGA", pd.read_csv(os.path.join(x, "origa_predictions.csv")),
               os.path.join(R, "cdr", "origa_cdr_values.csv"))]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.3), sharey=True)
    for ax, (title, d, cdr_path) in zip(axes, panels):
        fpr, tpr, _ = roc_curve(d["label"], d["prob"])
        ax.plot(fpr, tpr, color=C[0], lw=2, label=f"Ensemble, no adaptation, AUC {roc_auc_score(d['label'], d['prob']):.3f}")
        if os.path.exists(cdr_path):
            c = pd.read_csv(cdr_path)
            fpr, tpr, _ = roc_curve(c["label"], c["cdr"])
            ax.plot(fpr, tpr, color=C[3], lw=1.6, ls="--",
                    label=f"Expert-contour CDR (oracle), AUC {roc_auc_score(c['label'], c['cdr']):.3f}")
        ax.plot([0, 1], [0, 1], ls=":", color=MUTED, lw=1)
        ax.set_xlabel("1 − specificity"); ax.set_title(title)
        ax.legend(loc="lower right", fontsize=6.8); style(ax)
    axes[0].set_ylabel("Sensitivity")
    fig.tight_layout()
    save(fig, "fig_roc_external")


def fig_confusion_test():
    m = load_json(os.path.join(IDIR, "metrics.json"))
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.7))
    for ax, f, thr, title in [(axes[0], "test_predictions_image_level.csv", m["calibrated_image_threshold"], "Image level"),
                              (axes[1], "test_predictions_patient_level.csv", m["calibrated_patient_threshold"], "Patient level")]:
        d = pd.read_csv(os.path.join(IDIR, f))
        cm = confusion_matrix(d["label"].astype(int), (d["prob"] >= thr).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.3)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=11, color=INK)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["GON−", "GON+"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["GON−", "GON+"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{title} (threshold {thr:.3f})")
    fig.tight_layout()
    save(fig, "fig_confusion_test")


def fig_gradcam():
    gdir = os.path.join(R, "gradcam")
    sel = load_json(os.path.join(gdir, "selection.json"))
    import matplotlib.image as mpimg
    rows = []
    for cat in ("TP", "TN", "FP", "FN"):
        items = [r for r in sel["images"] if r["category"] == cat]
        if items:
            rows.append(items[0])
    fig, axes = plt.subplots(len(rows), 3, figsize=(6.0, 2.0 * len(rows)))
    names = {"TP": "True positive", "TN": "True negative", "FP": "False positive", "FN": "False negative"}
    for i, r in enumerate(rows):
        for j, (suffix, title) in enumerate([("input", "Input (masked)"), ("pred", "Predicted class"), ("true", "True class")]):
            ax = axes[i, j]
            ax.imshow(mpimg.imread(os.path.join(gdir, f"{r['stem']}_{suffix}.png")))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(title)
        axes[i, 0].set_ylabel(f"{names[r['category']]}\n{r['image']}, p = {r['ensemble_prob']:.2f}", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig_gradcam")


def fig_adaptation():
    res = pd.read_csv(os.path.join(R, "adaptation", "part2_all_runs.csv"))
    labels = {"zero_shot": "No adaptation", "bn_only": "BN statistics only",
              "head_only": "Head only (BN frozen)", "block_head_bnfrozen": "Last stage + head (BN frozen)",
              "block_head_bntrain": "Last stage + head (BN adapted)"}
    n_pat = res.groupby("fraction")["n_cal_patients"].mean().round().astype(int)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    offs = np.linspace(-1.2, 1.2, len(labels))
    for i, (mode, lab) in enumerate(labels.items()):
        g = res[res["mode"] == mode].groupby("fraction")["auc"]
        x = g.mean().index.values * 100 + offs[i]
        ax.errorbar(x, g.mean().values, yerr=g.std(ddof=1).fillna(0).values, color=C[i], marker=MARK[i],
                    ms=6, lw=1.8, capsize=3, label=lab)
    inet = os.path.join(R, "revision", "imagenet_baseline", "all_runs.csv")
    if os.path.exists(inet):
        ri = pd.read_csv(inet)
        for k, (mode, lab, ci) in enumerate([("head_only", "Head only, ImageNet start", 2),
                                             ("block_head_bnfrozen", "Last stage + head, ImageNet start", 3)]):
            g = ri[ri["mode"] == mode].groupby("fraction")["auc"]
            x = g.mean().index.values * 100 + offs[2 + k] + 0.6
            ax.errorbar(x, g.mean().values, yerr=g.std(ddof=1).fillna(0).values, color=C[ci], marker=MARK[ci],
                        mfc="white", ms=6, lw=1.4, ls="--", capsize=3, label=lab)
    cdrj = os.path.join(R, "revision", "papila_cdr", "papila_cdr.json")
    if os.path.exists(cdrj):
        v = load_json(cdrj)["fixed_eval_set"]["auc_cdr"]
        ax.axhline(v, color=INK, ls=":", lw=1.2, label=f"Expert-contour CDR, oracle ({v:.3f})")
    fr = sorted(res["fraction"].unique())
    ax.set_xticks([f * 100 for f in fr])
    ax.set_xticklabels([f"{f*100:.0f}%\n({n_pat[f]} patients)" for f in fr])
    ax.set_xlabel("Labeled PAPILA calibration set"); ax.set_ylabel("AUC, fixed evaluation set (196 eyes)")
    ax.set_ylim(0.45, 0.88); ax.legend(fontsize=6.5, loc="upper left", ncol=2); style(ax); ax.grid(axis="x", visible=False)
    save(fig, "fig_adaptation")


def fig_reliability():
    s = load_json(os.path.join(R, "supplementary_stats.json"))["calibration"]
    titles = {"hygd_test_image": "HYGD test, image", "hygd_test_patient": "HYGD test, patient",
              "papila_per_eye": "PAPILA, no adaptation", "origa": "ORIGA, no adaptation"}
    keys = [k for k in titles if k in s]
    fig, axes = plt.subplots(1, len(keys), figsize=(1.9 * len(keys) + 0.4, 2.3), sharey=True)
    for i, (ax, k) in enumerate(zip(np.atleast_1d(axes), keys)):
        b = np.array(s[k]["reliability_bins"])
        ax.plot([0, 1], [0, 1], ls=":", color=MUTED, lw=1)
        ax.plot(b[:, 0], b[:, 1], color=C[0], marker="o", ms=4, lw=1.6)
        if b.shape[1] > 2:                       # bin counts as a strip along the bottom
            ax.bar(b[:, 0], 0.18 * b[:, 2] / b[:, 2].max(), width=0.07, bottom=0, color=MUTED, alpha=0.35)
            for xx, nn in zip(b[:, 0], b[:, 2]):
                ax.text(xx, 0.19 * nn / b[:, 2].max() + 0.01, f"{int(nn)}", ha="center", fontsize=5, color=MUTED)
        ax.set_title(f"{titles[k]}\nBrier {s[k]['brier']:.3f}, ECE {s[k]['ece']:.3f}", fontsize=8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Mean predicted probability", fontsize=7.5)
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.set_ylabel("Observed GON+ fraction")
        style(ax)
    fig.text(0.5, -0.02, "Gray bars: number of images per bin.", ha="center", fontsize=6.5, color=MUTED)
    fig.tight_layout()
    save(fig, "fig_reliability")


def fig_width_vs_label():
    a = load_json(os.path.join(R, "dataset_audit.json"))["width_vs_label"]
    b = a["buckets"]
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    x = np.arange(len(b))
    ax.bar(x, [r["gon_pos_pct"] for r in b], color=C[0], width=0.55)
    for i, r in enumerate(b):
        ax.text(i, r["gon_pos_pct"] + 2, f"{r['gon_pos_pct']:.1f}%\n(n = {r['n']})", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([r["bucket"] for r in b], fontsize=7.5)
    ax.set_ylim(0, 118); ax.set_ylabel("GON+ images (%)"); ax.set_xlabel("Image width")
    ax.set_title(f"HYGD: diagnosis by image width (AUC of width alone {a['auc_width_alone']:.2f})", fontsize=8)
    style(ax); ax.grid(axis="x", visible=False)
    save(fig, "fig_width_vs_label")


def fig_s_gradcam_all():
    """Supplementary: every selected Grad-CAM image (4 TP, 4 TN, all FP, all FN)."""
    gdir = os.path.join(R, "gradcam")
    sel = load_json(os.path.join(gdir, "selection.json"))["images"]
    import matplotlib.image as mpimg
    names = {"TP": "TP", "TN": "TN", "FP": "FP", "FN": "FN"}
    nrow = (len(sel) + 1) // 2                      # two groups of three columns, side by side
    fig, axes = plt.subplots(nrow, 6, figsize=(10.0, 1.7 * nrow))
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")
    for k, r in enumerate(sel):
        i, g = k % nrow, k // nrow
        for j, (suffix, title) in enumerate([("input", "Input (masked)"), ("pred", "Predicted class"), ("true", "True class")]):
            ax = axes[i, 3 * g + j]
            ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
            ax.imshow(mpimg.imread(os.path.join(gdir, f"{r['stem']}_{suffix}.png")))
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=8)
        axes[i, 3 * g].set_ylabel(f"{names[r['category']]} {r['image']}\np = {r['ensemble_prob']:.2f}", fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig_s_gradcam_all")


def fig_s_acquisition():
    """Supplementary: how well acquisition properties alone predict the HYGD label."""
    s = load_json(os.path.join(R, "revision", "shortcut", "shortcut.json"))
    lab = {"width": "Image width", "file_kb": "File size", "quality": "Quality score", "mean_r": "Mean red",
           "mean_g": "Mean green", "mean_b": "Mean blue", "sd_g": "Green SD", "sharpness": "Sharpness",
           "fov_fill": "Field-of-view fill"}
    single = s["single_feature_auc"]
    cv = s["grouped_cv_auc"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), gridspec_kw={"width_ratios": [1.5, 1]})
    k = list(single)
    v = [max(single[f], 1 - single[f]) for f in k]
    axes[0].barh([lab[f] for f in k], v, color=C[0])
    axes[0].axvline(0.5, color=MUTED, ls=":", lw=1); axes[0].set_xlim(0.4, 1)
    axes[0].set_xlabel("AUC of feature alone (direction-free)"); style(axes[0]); axes[0].grid(axis="y", visible=False)
    names = [("all_features", "All features"), ("all_except_width", "All except width"), ("width_only", "Width only"),
             ("quality_only", "Quality only")]
    axes[1].bar(range(len(names)), [cv[n]["mean"] for n, _ in names], yerr=[cv[n]["sd"] for n, _ in names],
                color=C[1], capsize=3, width=0.6)
    axes[1].set_xticks(range(len(names))); axes[1].set_xticklabels([t for _, t in names], rotation=30, ha="right", fontsize=7)
    axes[1].axhline(0.5, color=MUTED, ls=":", lw=1); axes[1].set_ylim(0.4, 1)
    axes[1].set_ylabel("Patient-grouped CV AUC"); style(axes[1]); axes[1].grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig_s_acquisition")


def main():
    for fn in [fig_study_design, fig_roc_internal, fig_roc_external, fig_confusion_test, fig_gradcam,
               fig_adaptation, fig_reliability, fig_width_vs_label, fig_s_gradcam_all, fig_s_acquisition]:
        try:
            fn()
        except Exception as e:
            print(f"  skipped {fn.__name__}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
