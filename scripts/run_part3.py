"""Part 3: statistical testing, explainability and ablation.

    python scripts/run_part3.py                  # everything
    python scripts/run_part3.py --skip-ablation  # faster: no model variants

Needs the Part 2 outputs in results/<group>/ and the raw data in data/raw/.
The 2025 test set is not used.
"""
import argparse
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.huber import config as C
from src.huber.part3 import (ablation_analysis, common, feature_importance,
                             local_explainability, ranking_stability,
                             statistical_testing, verify)


def analysis_status(ablation_ran):
    """What was and was not executed, so nothing looks complete when it is not."""
    rows = [
        ("Descriptive statistics, paired tests, optimism gaps", "done", "Huber, Huber_default, Persistence"),
        ("Permutation importance", "done", "all 3 models, 15 validation folds"),
        ("Linear coefficients with bootstrap CI", "done", "Huber, Huber_default"),
        ("SHAP (optional)", "done", "exact closed form for the two linear models"),
        ("Ranking stability", "done", "Persistence uses one input, so rankings are not assessable"),
        ("Local explanations", "done", "temporal CV validation rows"),
        ("Ablation: features and preprocessing", "done" if ablation_ran else "skipped",
         "tuned Huber only, temporal CV"),
        ("Ablation: validation schemes", "done" if ablation_ran else "skipped", "from saved scores"),
        ("ElasticNet, SVR-RBF, XGBoost, SARIMAX, LSTM, CNN-LSTM, Stacking", "not available",
         "no code, predictions or results for these models in this project"),
    ]
    return pd.DataFrame(rows, columns=["analysis", "status", "detail"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    np.random.seed(C.SEED)

    print("1) Refit saved folds and check them against Part 2")
    ctx = common.build_context()
    common.save(ctx["checks"], "reproduction_check.csv")
    print(f"  max RMSE difference: {ctx['checks'].abs_diff.max():.1e}")
    if ctx["bad_folds"]:
        print(f"  WARNING: temporal fold(s) {ctx['bad_folds']} do not have a 1-day gap")

    steps = [("2) Statistical testing", statistical_testing),
             ("3) Feature importance, coefficients, SHAP", feature_importance),
             ("4) Ranking stability", ranking_stability),
             ("5) Local explanations", local_explainability)]
    if not args.skip_ablation:
        steps.append(("6) Ablation study", ablation_analysis))
    for title, module in steps:
        print(title)
        module.run(ctx)

    common.save(analysis_status(not args.skip_ablation), "analysis_status.csv")
    print("7) Verification")
    common.save(verify.run(ctx, ablation_ran=not args.skip_ablation), "verification.csv")
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib"]
    common.save(pd.DataFrame([{
        "python": platform.python_version(), **{p: version(p) for p in packages},
        "seed": C.SEED, "runtime_s": time.perf_counter() - start}]), "run_info.csv")
    print(f"Done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
