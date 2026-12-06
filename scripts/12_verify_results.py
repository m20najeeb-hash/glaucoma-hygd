"""
12_verify_results.py -- compare every reproduced number with the value printed in the paper.

expected_results.json lists each check: where to read the value (results file + key
path), the value reported in the paper, and the tolerance. Values reported to three
decimals use a tolerance of 0.0015 (rounding plus tiny GPU floating-point differences).

Status: PASS / FAIL / MISSING (results file not produced yet) / INFO (stochastic
retraining results, reported for reference only).

Usage:
    python scripts/12_verify_results.py
Output: printed table + results/verification_report.csv
Exit code 1 if any check FAILs.
"""
import os
import sys
import json

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_value(spec):
    path = os.path.join(config.RESULTS_DIR, spec["file"])
    if not os.path.exists(path):
        return None, "MISSING"
    if path.endswith(".json"):
        with open(path) as f:
            v = json.load(f)
        for k in spec["key"]:
            if isinstance(v, list):
                if isinstance(k, dict):        # select list element by field match
                    v = [x for x in v if all(x.get(a) == b for a, b in k.items())][0]
                else:
                    v = v[int(k)]
            else:
                v = v[k]
        return v, None
    if path.endswith(".csv"):
        d = pd.read_csv(path)
        for col, val in spec.get("where", {}).items():
            d = d[d[col] == val]
        series = d[spec["column"]]
        agg = spec.get("agg", "first")
        return (float(series.iloc[0]) if agg == "first" else float(getattr(series, agg)())), None
    raise ValueError(path)


def main():
    with open(os.path.join(ROOT, "expected_results.json"), encoding="utf-8") as f:
        checks = json.load(f)["checks"]
    rows = []
    for c in checks:
        try:
            got, status = get_value(c)
        except (KeyError, IndexError, ValueError) as e:
            got, status = None, f"MISSING ({type(e).__name__})"
        if status is None:
            if c.get("info_only"):
                status = "INFO"
            else:
                status = "PASS" if abs(float(got) - float(c["expected"])) <= c.get("tol", 0.0015) else "FAIL"
        rows.append({"section": c["section"], "check": c["name"], "expected": c["expected"],
                     "reproduced": None if got is None else round(float(got), 4), "status": status})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 160, "display.max_rows", 500, "display.max_colwidth", 60)
    print(df.to_string(index=False))
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    df.to_csv(os.path.join(config.RESULTS_DIR, "verification_report.csv"), index=False)
    counts = df["status"].str.split(" ").str[0].value_counts().to_dict()
    print("\nSummary:", counts)
    sys.exit(1 if counts.get("FAIL", 0) else 0)


if __name__ == "__main__":
    main()
