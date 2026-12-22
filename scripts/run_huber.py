"""Run all of Part 6 for the Huber Regressor.

    python scripts/run_huber.py                # development only (run as often as needed)
    python scripts/run_huber.py --final-test   # ONCE, when everything is frozen
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.huber import config as C
from src.huber import explain, robustness, train
from src.huber.data import load_data

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib"]


def save(table, name):
    table.to_csv(C.OUT_DIR / name, index=False, encoding="utf-8")
    print(f"  saved {name}")


def experiment_log(features, params, runtime, search_s):
    """experiments.csv: what was run, where and with which versions."""
    cfg = {"scenario": C.SCENARIO, "features": features, "eps_grid": C.EPSILON_GRID,
           "alpha_grid": C.ALPHA_GRID, "max_iter": C.MAX_ITER, "final": params}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                         cwd=ROOT, stderr=subprocess.DEVNULL,
                                         text=True).strip()
    except Exception:
        commit = "no-git"
    return pd.DataFrame([{
        "date": datetime.now().isoformat(timespec="seconds"), "model": "Huber",
        "seed": C.SEED, "python": platform.python_version(),
        **{p: version(p) for p in PACKAGES},
        "os": platform.platform(), "processor": platform.processor() or platform.machine(),
        "cpu_cores": os.cpu_count(), "git_commit": commit, "n_features": len(features), "total_runtime_s": runtime,
        "final_search_time_s": search_s,
        "config_hash": hashlib.sha256(json.dumps(cfg).encode()).hexdigest()[:12],
        "config": json.dumps(cfg)}])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()

    start = time.perf_counter()
    np.random.seed(C.SEED)
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, features = load_data()
    print(f"Scenario={C.SCENARIO} | rows={len(df)} | features={len(features)}")

    print("1) Nested CV on temporal / spatial / random folds")
    results, hp_rows, fitted, oof = train.run_cv(df, features)
    summary, gaps, paired = train.summarise(results)
    save(results, "results.csv")
    save(summary, "results_summary.csv")
    save(gaps, "optimism_gaps.csv")
    save(paired, "paired_differences.csv")
    save(oof, "predictions_cv.csv")

    print("2) Top-3 configurations and robustness")
    params, top_rows, search_s = train.select_final(df, features)
    save(pd.DataFrame(top_rows + hp_rows), "hyperparameters.csv")
    print(f"  final parameters: {params}")

    print("3) Training-set size and station errors")
    curve, plateau = robustness.learning_curve(df, features, fitted)
    save(curve, "learning_curve.csv")
    save(robustness.station_errors(df, oof), "station_errors.csv")
    save(robustness.spatial_fold_ci(df, oof), "spatial_fold_ci.csv")
    print(f"  plateau at fraction: {plateau}")

    print("4) Explainability")
    imp = explain.permutation_table(df, features, fitted)
    save(imp, "feature_importance.csv")
    save(explain.ranking_stability(imp), "ranking_stability.csv")
    save(explain.coefficient_ci(df, features, params), "coefficients_ci.csv")
    save(explain.local_cases(df, features, fitted, oof), "local_explanations.csv")

    if args.final_test:
        print(f"5) FINAL TEST on {C.TEST_YEAR}")
        overall, monthly = robustness.final_test(df, features, params)
        save(overall, "test_results.csv")
        save(monthly, "test_monthly.csv")

    save(experiment_log(features, params, time.perf_counter() - start, search_s),
         "experiments.csv")
    (ROOT / "requirements_huber.txt").write_text(
        "".join(f"{p}=={version(p)}\n" for p in PACKAGES), encoding="utf-8")
    print(f"Done in {time.perf_counter() - start:.0f} s -> {C.OUT_DIR}")


if __name__ == "__main__":
    main()
