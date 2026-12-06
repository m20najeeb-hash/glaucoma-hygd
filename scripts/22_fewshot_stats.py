"""
22_fewshot_stats.py -- paired statistics for the few-shot experiments without pseudo-replication
(revision 2).

The few-shot results come from 15 calibration draws (3 sizes x 5 repeats) evaluated on ONE
fixed evaluation set. Pooling the 15 draws in a single Wilcoxon test treats them as
independent replicates and ignores the uncertainty of the evaluation set itself. This
script reports, for every paired comparison:

  per size     mean dAUC, SD and 95% t-interval over the 5 draws, number of draws in which
               method A is higher, exact sign-flip permutation p (n = 5, so p >= 0.0625)
  pooled       paired model dAUC = size effect + error (equivalent to a linear mixed model
               with a random intercept per draw); t-test of the size-averaged dAUC, df = 12
  eval-set     when evaluation-set predictions were saved (steps 23-25): patient-clustered
  bootstrap    bootstrap of the evaluation set (2,000 resamples); in each resample the AUC
               of every draw is recomputed and the mean dAUC over draws is taken. This is
               the interval reviewers asked for: it reflects the finite evaluation set.

Missing inputs are skipped, so the script can be run after any subset of steps
07, 14, 20, 23, 24, 25. CPU only, a few minutes.
Usage:
    python scripts/22_fewshot_stats.py
Outputs: results/revision/fewshot_stats/{comparisons.csv, fewshot_stats.json}
"""
import os
import sys
import itertools

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from hygd.stats import save_json

R = config.RESULTS_DIR
OUT = os.path.join(R, "revision", "fewshot_stats")
N_BOOT = 2000


# ----------------------------------------------------------------------------- sources
def runs_table(path, filt=None, auc="auc"):
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    if filt:
        for k, v in filt.items():
            d = d[d[k] == v]
    return d[["fraction", "repeat", auc]].rename(columns={auc: "auc"}).reset_index(drop=True) if len(d) else None


def preds_loader(folder, pattern, eval_csv, name_col):
    """Returns (eval DataFrame with name/patient/label, function(frac, rep) -> predictions) or None."""
    ev = os.path.join(folder, eval_csv)
    if not os.path.exists(ev):
        return None
    e = pd.read_csv(ev).rename(columns={name_col: "name"})
    def get(frac, rep):
        f = os.path.join(folder, pattern.format(f=int(round(frac * 100)), r=rep))
        return np.load(f) if os.path.exists(f) else None
    return e, get


def sources():
    S = {}
    a7 = os.path.join(R, "adaptation", "part2_all_runs.csv")
    for mode in ["block_head_bnfrozen", "block_head_bntrain", "head_only"]:
        S[f"single_hygd_{mode}"] = (runs_table(a7, {"mode": mode}), None)
    a14 = os.path.join(R, "revision", "imagenet_baseline", "all_runs.csv")
    for mode in ["block_head_bnfrozen", "head_only"]:
        S[f"single_imagenet_{mode}"] = (runs_table(a14, {"mode": mode}), None)

    fp = os.path.join(R, "revision", "foundation_probe")
    fr = os.path.join(fp, "fewshot_runs_all.csv")
    fr = fr if os.path.exists(fr) else os.path.join(fp, "fewshot_runs.csv")
    pl = preds_loader(os.path.join(fp, "fewshot_preds"), "{enc}__f{{f}}_r{{r}}.npy", "eval_set.csv", "name")
    for enc in ["retfound", "dinov2_vitl14", "vit_l_in21k", "imagenet_r50", "hygd_r50"]:
        loader = None
        if pl:
            ev, _ = pl
            pat = os.path.join(fp, "fewshot_preds", f"{enc}__f{{f}}_r{{r}}.npy")
            loader = (ev, lambda f, r, pat=pat: np.load(pat.format(f=int(round(f * 100)), r=r))
                      if os.path.exists(pat.format(f=int(round(f * 100)), r=r)) else None)
        S[f"probe_{enc}"] = (runs_table(fr, {"encoder": enc}), loader)

    ae = os.path.join(R, "revision", "adaptation_ensemble")
    pl = preds_loader(os.path.join(ae, "preds"), "", os.path.join("..", "eval_set.csv"), "image_name")
    for init in ["hygd", "imagenet"]:
        loader = None
        if pl:
            ev, _ = pl
            pat = os.path.join(ae, "preds", f"ENSEMBLE__{init}__block_head_bnfrozen__f{{f}}_r{{r}}.npy")
            loader = (ev, lambda f, r, pat=pat: np.load(pat.format(f=int(round(f * 100)), r=r))
                      if os.path.exists(pat.format(f=int(round(f * 100)), r=r)) else None)
        S[f"ensemble_{init}"] = (runs_table(os.path.join(ae, "runs.csv"), {"init": init, "model": "ensemble"}), loader)
        loader1 = None
        if pl:
            pat1 = os.path.join(ae, "preds", f"resnet50_fold0__{init}__block_head_bnfrozen__f{{f}}_r{{r}}.npy")
            loader1 = (ev, lambda f, r, pat=pat1: np.load(pat.format(f=int(round(f * 100)), r=r))
                       if os.path.exists(pat.format(f=int(round(f * 100)), r=r)) else None)
        S[f"member_r50f0_{init}"] = (runs_table(os.path.join(ae, "runs.csv"), {"init": init, "model": "resnet50_fold0"}), loader1)

    rf = os.path.join(R, "revision", "retfound_ft")
    pl = preds_loader(os.path.join(rf, "preds"), "retfound_ft__f{f}_r{r}.npy", "eval_set.csv", "name")
    S["retfound_ft"] = (runs_table(os.path.join(rf, "fewshot_runs.csv")), pl)
    return {k: v for k, v in S.items() if v[0] is not None}


COMPARISONS = [
    ("single_hygd_block_head_bnfrozen", "single_hygd_block_head_bntrain"),
    ("single_hygd_head_only", "single_hygd_block_head_bntrain"),
    ("single_hygd_block_head_bnfrozen", "single_imagenet_block_head_bnfrozen"),
    ("single_hygd_head_only", "single_imagenet_head_only"),
    ("probe_retfound", "probe_imagenet_r50"),
    ("probe_retfound", "probe_hygd_r50"),
    ("probe_hygd_r50", "probe_imagenet_r50"),
    ("probe_retfound", "probe_dinov2_vitl14"),
    ("probe_retfound", "probe_vit_l_in21k"),
    ("ensemble_hygd", "ensemble_imagenet"),
    ("ensemble_hygd", "member_r50f0_hygd"),
    ("retfound_ft", "ensemble_hygd"),
    ("retfound_ft", "ensemble_imagenet"),
    ("retfound_ft", "probe_retfound"),
    ("probe_retfound", "ensemble_hygd"),
]


# ----------------------------------------------------------------------------- statistics
def sign_flip_p(d):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    flips = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    return float(np.mean(np.abs((flips * d).mean(1)) >= obs - 1e-12))


def per_size_and_pooled(a, b):
    m = a.merge(b, on=["fraction", "repeat"], suffixes=("_a", "_b"))
    m["d"] = m["auc_a"] - m["auc_b"]
    out = {"n_draws": int(len(m)), "per_size": {}}
    resid, size_means = [], []
    for frac, g in m.groupby("fraction"):
        d = g["d"].values
        n = len(d)
        sd = float(d.std(ddof=1)) if n > 1 else float("nan")
        half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
        out["per_size"][str(frac)] = {"n": n, "mean_a": float(g["auc_a"].mean()), "mean_b": float(g["auc_b"].mean()),
                                      "mean_delta": float(d.mean()), "sd_delta": sd,
                                      "ci95": [float(d.mean() - half), float(d.mean() + half)],
                                      "n_a_higher": int((d > 0).sum()), "sign_flip_p": sign_flip_p(d)}
        resid.extend(d - d.mean())
        size_means.append(d.mean())
    k, n = len(size_means), len(m)
    if n - k > 0:
        s2 = np.sum(np.square(resid)) / (n - k)
        counts = m.groupby("fraction").size().values
        se = np.sqrt(s2 * np.sum(1.0 / counts) / k ** 2)
        mu = float(np.mean(size_means))
        t = mu / se if se > 0 else float("inf")
        out["pooled"] = {"size_averaged_delta": mu, "se": float(se), "df": int(n - k),
                         "ci95": [float(mu - stats.t.ppf(0.975, n - k) * se), float(mu + stats.t.ppf(0.975, n - k) * se)],
                         "p": float(2 * stats.t.sf(abs(t), n - k)), "n_a_higher": int((m["d"] > 0).sum())}
    return out, m


def eval_bootstrap(la, lb, m):
    """Patient-clustered bootstrap of the evaluation set; mean dAUC over all draws."""
    (ea, ga), (eb, gb) = la, lb
    names = ea["name"].values
    order_b = pd.Series(np.arange(len(eb)), index=eb["name"].values).reindex(names).values
    if np.any(pd.isna(order_b)):
        return None
    order_b = order_b.astype(int)
    y, pats = ea["label"].values.astype(int), ea["patient"].values
    PA, PB, keys = [], [], []
    for _, r in m.iterrows():
        pa, pb = ga(r["fraction"], int(r["repeat"])), gb(r["fraction"], int(r["repeat"]))
        if pa is None or pb is None:
            continue
        PA.append(pa); PB.append(pb[order_b]); keys.append(r["fraction"])
    if not PA:
        return None
    PA, PB, keys = np.array(PA), np.array(PB), np.array(keys)
    up = np.unique(pats)
    idx = {p: np.where(pats == p)[0] for p in up}
    rng = np.random.default_rng(config.EVAL["bootstrap_seed"])

    def mean_delta(sel):
        yy = y[sel]
        if yy.min() == yy.max():
            return None, None
        d = np.array([roc_auc_score(yy, PA[i, sel]) - roc_auc_score(yy, PB[i, sel]) for i in range(len(PA))])
        return d.mean(), {f: d[keys == f].mean() for f in np.unique(keys)}

    obs, obs_f = mean_delta(np.arange(len(y)))
    boots, boots_f = [], {f: [] for f in np.unique(keys)}
    for _ in range(N_BOOT):
        sel = np.concatenate([idx[p] for p in rng.choice(up, len(up), replace=True)])
        d, df_ = mean_delta(sel)
        if d is None:
            continue
        boots.append(d)
        for f in df_:
            boots_f[f].append(df_[f])
    boots = np.array(boots)
    res = {"n_draws_used": int(len(PA)), "mean_delta": float(obs), "ci95": [float(np.percentile(boots, 2.5)),
                                                                            float(np.percentile(boots, 97.5))],
           "p": float(min(1.0, max(2 * min((boots <= 0).mean(), (boots >= 0).mean()), 1 / len(boots)))),
           "n_boot": int(len(boots)), "per_size": {}}
    for f, v in boots_f.items():
        v = np.array(v)
        res["per_size"][str(f)] = {"mean_delta": float(obs_f[f]), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                                   "p": float(min(1.0, max(2 * min((v <= 0).mean(), (v >= 0).mean()), 1 / len(v))))}
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    S = sources()
    print("available sources: " + ", ".join(S))
    out, rows = {}, []
    for a, b in COMPARISONS:
        if a not in S or b not in S:
            continue
        r, m = per_size_and_pooled(S[a][0], S[b][0])
        if S[a][1] and S[b][1]:
            bt = eval_bootstrap(S[a][1], S[b][1], m)
            if bt:
                r["eval_set_bootstrap"] = bt
        key = f"{a}__minus__{b}"
        out[key] = r
        print(f"\n{a}  minus  {b}")
        for f, s in r["per_size"].items():
            print(f"  {float(f) * 100:3.0f}%: dAUC {s['mean_delta']:+.3f} (95% CI {s['ci95'][0]:+.3f} to {s['ci95'][1]:+.3f}), "
                  f"higher {s['n_a_higher']}/{s['n']}, sign-flip p {s['sign_flip_p']:.3f}")
            rows.append({"comparison": key, "size": f, **{k: v for k, v in s.items() if k != "ci95"},
                         "ci_low": s["ci95"][0], "ci_high": s["ci95"][1]})
        if "pooled" in r:
            p = r["pooled"]
            print(f"  pooled (size effect removed): dAUC {p['size_averaged_delta']:+.3f} "
                  f"({p['ci95'][0]:+.3f} to {p['ci95'][1]:+.3f}), t-test p {p['p']:.4f}, df {p['df']}")
            rows.append({"comparison": key, "size": "pooled", "mean_delta": p["size_averaged_delta"], "ci_low": p["ci95"][0],
                         "ci_high": p["ci95"][1], "p_pooled": p["p"], "n_a_higher": p["n_a_higher"]})
        if "eval_set_bootstrap" in r:
            e = r["eval_set_bootstrap"]
            print(f"  eval-set bootstrap: dAUC {e['mean_delta']:+.3f} ({e['ci95'][0]:+.3f} to {e['ci95'][1]:+.3f}), p {e['p']:.4f}")
            rows.append({"comparison": key, "size": "eval_bootstrap", "mean_delta": e["mean_delta"], "ci_low": e["ci95"][0],
                         "ci_high": e["ci95"][1], "p_bootstrap": e["p"]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "comparisons.csv"), index=False)
    save_json(out, os.path.join(OUT, "fewshot_stats.json"))
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
