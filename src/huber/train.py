"""Sections 6.1-6.3 and 6.5: nested cross-validation, final hyperparameters."""
import pickle
import time

import numpy as np
import pandas as pd

from src.splits import load_shared_folds
from src.huber import config as C
from .model import (bootstrap_ci, grid_search, inner_splits, make_pipeline,
                    metrics)


def run_cv(df, features):
    """For each scheme and outer fold: tune on the training fold ONLY,
    refit, then score once on the validation fold."""
    X, y = df[features], df["pm25"].to_numpy()
    rows, hp_rows, fitted, oof = [], [], {}, []

    for scheme in C.SCHEMES:
        for fold, (tr, va) in enumerate(load_shared_folds(scheme)):
            t0 = time.perf_counter()
            train_df = df.iloc[tr]
            best = grid_search(train_df, features, inner_splits(train_df, scheme))[0]
            search_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            pipe = make_pipeline(best["epsilon"], best["alpha"]).fit(X.iloc[tr], y[tr])
            train_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            pred = pipe.predict(X.iloc[va])
            infer_s = time.perf_counter() - t0

            # Comparators on exactly the same rows
            default = make_pipeline(**C.DEFAULT_PARAMS).fit(X.iloc[tr], y[tr])
            preds = {"Huber": pred, "Huber_default": default.predict(X.iloc[va])}
            if C.SCENARIO == "forecast":   # naive "tomorrow = today" baseline
                preds["Persistence"] = (df["pm25_lag_1"].iloc[va]
                                        .fillna(np.median(y[tr])).to_numpy())

            model = pipe.named_steps["model"]
            for name, p in preds.items():
                row = {"model": name, "scheme": scheme, "fold": fold,
                       "n_train": len(tr), "n_validation": len(va), **metrics(y[va], p)}
                if name == "Huber":
                    row.update(search_time_s=search_s, train_time_s=train_s,
                               inference_time_s=infer_s, inference_n=len(va),
                               model_size_bytes=len(pickle.dumps(pipe)),
                               n_parameters=model.coef_.size + 2,  # + intercept, scale
                               n_iter=model.n_iter_)
                rows.append(row)

            hp_rows.append({"model": "Huber", "stage": "nested_cv", "scheme": scheme,
                            "fold": fold, "epsilon": best["epsilon"],
                            "alpha": best["alpha"], "RMSE": best["RMSE"]})
            fitted[(scheme, fold)] = (pipe, tr, va, best)
            oof.append(pd.DataFrame({"row_id": va, "scheme": scheme, "fold": fold,
                                     "y_true": y[va], "y_pred": pred}))
            print(f"  {scheme:8s} fold {fold}: RMSE={metrics(y[va], pred)['RMSE']:.3f} "
                  f"(eps={best['epsilon']}, alpha={best['alpha']})")

    return pd.DataFrame(rows), hp_rows, fitted, pd.concat(oof, ignore_index=True)


def summarise(results):
    """Mean, std, 95% CI, coefficient of variation (6.4.1) and optimism gaps."""
    out = []
    for (model, scheme), g in results.groupby(["model", "scheme"]):
        for m in ["RMSE", "MAE", "R2", "MAPE"]:
            lo, hi = bootstrap_ci(g[m])
            mean, std = g[m].mean(), g[m].std()
            out.append({"model": model, "scheme": scheme, "metric": m, "mean": mean,
                        "std": std, "ci95_low": lo, "ci95_high": hi,
                        "cv_percent": 100 * std / mean if m != "R2" else np.nan})

    rmse = results.groupby(["model", "scheme"])["RMSE"].mean()
    gaps = [{"model": m,
             "random_minus_temporal": rmse[m, "standard"] - rmse[m, "temporal"],
             "random_minus_spatial": rmse[m, "standard"] - rmse[m, "spatial"]}
            for m in results["model"].unique()]

    # Paired differences on the same folds (negative = Huber is better)
    paired = []
    wide = results.pivot_table(index=["scheme", "fold"], columns="model", values="RMSE")
    for scheme, g in wide.groupby(level="scheme"):
        for other in [c for c in wide.columns if c != "Huber"]:
            diff = (g["Huber"] - g[other]).to_numpy()
            lo, hi = bootstrap_ci(diff)
            paired.append({"scheme": scheme, "comparison": f"Huber - {other}",
                           "mean_RMSE_diff": diff.mean(), "ci95_low": lo,
                           "ci95_high": hi})
    return pd.DataFrame(out), pd.DataFrame(gaps), pd.DataFrame(paired)


def select_final(df, features):
    """Top-3 configurations + neighbour robustness test (6.5), using temporal CV
    on the development set. The test year is never involved."""
    dev = df[df["date"].dt.year < C.TEST_YEAR]
    X, y = df[features], df["pm25"].to_numpy()
    folds = load_shared_folds("temporal")

    t0 = time.perf_counter()
    ranking = grid_search(df, features, folds)
    search_s = time.perf_counter() - t0
    score = {(r["epsilon"], r["alpha"]): r["RMSE"] for r in ranking}
    assert max(va.max() for _, va in folds) < len(dev), "test rows inside a fold"

    rows, neighbours = [], []
    for rank, cfg in enumerate(ranking[:3], start=1):
        changes = []
        for name, grid in [("epsilon", C.EPSILON_GRID), ("alpha", C.ALPHA_GRID)]:
            i = grid.index(cfg[name])
            for j in (i - 1, i + 1):          # one step below and above
                if 0 <= j < len(grid):        # no neighbour beyond the grid edge
                    nb = {**cfg, name: grid[j]}
                    rmse = score[(nb["epsilon"], nb["alpha"])]
                    changes.append(abs(rmse - cfg["RMSE"]) / cfg["RMSE"])
                    neighbours.append({"model": "Huber", "stage": "neighbour",
                                       "scheme": "temporal", "rank": rank,
                                       "epsilon": nb["epsilon"], "alpha": nb["alpha"],
                                       "RMSE": rmse})
        worst = max(changes)
        rows.append({"model": "Huber", "stage": "top3", "scheme": "temporal",
                     "rank": rank, **cfg, "max_neighbour_change_pct": 100 * worst,
                     "verdict": "stable" if worst < C.STABILITY_TOL else "unstable"})

    # Keep the best STABLE configuration (fall back to the best one)
    final = next((r for r in rows if r["verdict"] == "stable"), rows[0])
    rows.append({**final, "stage": "final_selected"})
    params = {"epsilon": final["epsilon"], "alpha": final["alpha"]}
    return params, rows + neighbours, search_s
