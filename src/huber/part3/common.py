"""Shared paths, saved-result loaders and fold reconstruction for Part 3.

No fitted model was saved by Part 2, so each fold is refitted with the
hyperparameters Part 2 recorded (no new search) and the result is checked
against the saved predictions before anything else uses it.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from src.splits import load_shared_folds
from src.huber import config as C
from src.huber.data import load_data
from src.huber.model import make_pipeline, metrics

OUT_DIR = C.OUT_DIR / "part3"
FIG_ROOT = C.FIG_DIR / "part3"
MODELS = ["Huber", "Huber_default", "Persistence"]
LINEAR_MODELS = ["Huber", "Huber_default"]
SCHEMES = C.SCHEMES
SCHEME_LABEL = {"temporal": "Temporal CV", "spatial": "Spatial CV",
                "standard": "Random K-Fold"}
# Fixed colour per model, in every figure
COLOR = {"Huber": "#257de0", "Huber_default": "#f47230", "Persistence": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
REPRODUCTION_TOL = 1e-4          # maximum allowed |RMSE difference| vs Part 2

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 9,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


class PersistenceModel(BaseEstimator, RegressorMixin):
    """Part 2 baseline: tomorrow = today, training median when the lag is missing."""

    def fit(self, X, y):
        self.fallback_ = float(np.median(y))
        return self

    def predict(self, X):
        return X["pm25_lag_1"].fillna(self.fallback_).to_numpy()


def read_saved(name):
    path = C.OUT_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run Part 2 first: python scripts/run_huber.py")
    return pd.read_csv(path)


def save(table, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / name, index=False, encoding="utf-8")
    print(f"  saved {(OUT_DIR / name).relative_to(C.PROJECT_ROOT).as_posix()}")


def save_figure(fig, group, name):
    folder = FIG_ROOT / group
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def final_params():
    hp = read_saved("hyperparameters.csv")
    row = hp[hp["stage"] == "final_selected"].iloc[0]
    return {"epsilon": float(row["epsilon"]), "alpha": float(row["alpha"])}


def noncompliant_temporal_folds(df):
    """Temporal folds whose train/validation gap is not the required 1 day."""
    bad = []
    for fold, (tr, va) in enumerate(load_shared_folds("temporal")):
        gap = (df["date"].iloc[va].min() - df["date"].iloc[tr].max()).days - 1
        if gap != 1:
            bad.append(fold)
    return bad


def build_context():
    """Load data, refit the three models on every saved fold and verify them."""
    df, features = load_data()
    cfg = read_saved("experiments.csv").iloc[-1]["config"]
    import json
    saved_features = json.loads(cfg)["features"]
    if saved_features != features:
        raise ValueError("Feature list differs from the one saved by Part 2. "
                         "Check SCENARIO in src/huber/config.py.")

    hp = read_saved("hyperparameters.csv")
    hp = hp[hp["stage"] == "nested_cv"].set_index(["scheme", "fold"])
    saved_res = read_saved("results.csv").set_index(["model", "scheme", "fold"])
    saved_oof = read_saved("predictions_cv.csv").set_index(["scheme", "row_id"])
    y = df["pm25"].to_numpy()

    fitted, checks, preds = {}, [], []
    for scheme in SCHEMES:
        for fold, (tr, va) in enumerate(load_shared_folds(scheme)):
            row = hp.loc[(scheme, fold)]
            models = {
                "Huber": make_pipeline(float(row["epsilon"]), float(row["alpha"])),
                "Huber_default": make_pipeline(**C.DEFAULT_PARAMS),
                "Persistence": PersistenceModel(),
            }
            for name, model in models.items():
                t0 = time.perf_counter()
                model.fit(df[features].iloc[tr], y[tr])
                fit_s = time.perf_counter() - t0
                pred = model.predict(df[features].iloc[va])
                rmse = metrics(y[va], pred)["RMSE"]
                saved = saved_res.loc[(name, scheme, fold), "RMSE"]
                check = {"model": name, "scheme": scheme, "fold": fold,
                         "rmse_saved": saved, "rmse_rebuilt": rmse,
                         "abs_diff": abs(rmse - saved), "fit_time_s": fit_s}
                if name == "Huber":
                    old = saved_oof.loc[scheme].loc[va, "y_pred"].to_numpy()
                    check["max_prediction_diff"] = float(np.max(np.abs(old - pred)))
                checks.append(check)
                fitted[(name, scheme, fold)] = model
                preds.append(pd.DataFrame({
                    "row_id": va, "model": name, "scheme": scheme, "fold": fold,
                    "y_true": y[va], "y_pred": pred}))
    checks = pd.DataFrame(checks)
    worst = checks["abs_diff"].max()
    if worst > REPRODUCTION_TOL:
        raise AssertionError(
            f"Refitted models do not reproduce Part 2 (max RMSE diff {worst:.2e}). "
            "Install the versions in requirements_huber.txt.")
    return {"df": df, "features": features, "fitted": fitted, "checks": checks,
            "preds": pd.concat(preds, ignore_index=True),
            "bad_folds": noncompliant_temporal_folds(df)}
