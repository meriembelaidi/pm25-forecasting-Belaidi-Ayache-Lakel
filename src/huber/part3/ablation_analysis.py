"""Section 8: ablation of the tuned Huber on the saved temporal folds.

Every variant follows the Part 2 protocol: 16-point grid tuned inside each
training fold, refit, one score on the validation fold, original PM2.5 scale.
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.splits import load_shared_folds
from src.huber import config as C
from src.huber.data import GASES
from src.huber.model import bootstrap_ci, inner_splits, make_pipeline, metrics
from .common import COLOR, INK, MUTED, SCHEME_LABEL, read_saved, save, save_figure

GAS_COLS = [f"{g}_lag_1" for g in GASES]
LOG_DIAG = "log1p target + log1p PM2.5 history (diagnostic)"
PM_HISTORY = ["pm25_lag_1", "pm25_rolling_mean_3", "pm25_rolling_mean_7"]
FAMILIES = {
    "AOD": ["AOD_lag_1", "AOD_change_lag_1", "AOD_rolling_mean_3", "AOD_rolling_mean_7"],
    "NO2/CO/O3 (with their flags)": GAS_COLS + [f"{c}_missing" for c in GAS_COLS],
    "Meteorology": ["temperature_celsius_lag_1", "pressure_mb_lag_1",
                    "wind_u_lag_1", "wind_v_lag_1"],
    "Calendar": ["day_of_year_sin", "day_of_year_cos"],
    "PM2.5 lag and rolling": PM_HISTORY,
    "All lag-derived history (PM2.5 + AOD rolling/change)":
        PM_HISTORY + ["AOD_change_lag_1", "AOD_rolling_mean_3", "AOD_rolling_mean_7"],
}


class GasKNNImputer(BaseEstimator, TransformerMixin):
    """KNN (k=5) for the gas columns, median for the rest. Neighbours are found on
    features standardised with TRAINING statistics; everything is fitted on the
    training rows only."""

    def __init__(self, gas_index=(), n_neighbors=5):
        self.gas_index = gas_index
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        # A gas column can be entirely empty in an early training window
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.scaler_ = StandardScaler().fit(X)      # ignores NaN
        Z = self.scaler_.transform(X)
        self.knn_ = KNNImputer(n_neighbors=self.n_neighbors, keep_empty_features=True).fit(Z)
        self.median_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(X)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        out = self.median_.transform(X)
        idx = list(self.gas_index)
        rows = np.isnan(X[:, idx]).any(axis=1)
        if rows.any():
            filled = self.scaler_.inverse_transform(
                self.knn_.transform(self.scaler_.transform(X[rows])))
            block = out[rows]
            # replace only cells that were missing and that KNN could estimate
            use = np.isnan(X[rows][:, idx]) & np.isfinite(filled[:, idx])
            block[:, idx] = np.where(use, filled[:, idx], block[:, idx])
            out[rows] = block
        return out


def _knn_pipeline(features, epsilon, alpha):
    return Pipeline([
        ("imputer", GasKNNImputer(tuple(features.index(c) for c in GAS_COLS))),
        ("scaler", StandardScaler()),
        ("model", HuberRegressor(epsilon=epsilon, alpha=alpha, max_iter=C.MAX_ITER))])


def variants(features):
    """name -> (category, feature list, pipeline factory, log1p target?)"""
    median = lambda f, e, a: make_pipeline(e, a)
    out = {"Full model": ("reference", features, median, False)}
    for name, drop in FAMILIES.items():
        missing = set(drop) - set(features)
        if missing:
            raise KeyError(f"Ablation family {name!r} names unknown features {missing}")
        out[f"Without {name}"] = ("feature_group",
                                  [f for f in features if f not in drop], median, False)
    out["KNN imputation for NO2/CO/O3"] = ("preprocessing", features, _knn_pipeline, False)
    out["Without missingness indicators"] = (
        "preprocessing", [f for f in features if not f.endswith("_missing")], median, False)
    out["log1p-transformed target"] = ("preprocessing", features, median, True)
    out[LOG_DIAG] = ("diagnostic", features, median, True)
    return out


def evaluate(df, features, factory, log_target):
    """Nested temporal CV. Tuning and scoring both use RMSE on the original scale."""
    X, y = df[features], df["pm25"].to_numpy()

    def fit_predict(tr_frame, tr_y, va_frame, eps, alpha):
        pipe = factory(features, eps, alpha)
        pipe.fit(tr_frame, np.log1p(tr_y) if log_target else tr_y)
        pred = pipe.predict(va_frame)
        return np.expm1(pred) if log_target else pred

    rows = []
    for fold, (tr, va) in enumerate(load_shared_folds("temporal")):
        train_df, train_y = X.iloc[tr], y[tr]
        splits = inner_splits(df.iloc[tr], "temporal")
        cache = {}                      # KNN is slow and does not depend on eps/alpha
        best = None
        for eps in C.EPSILON_GRID:
            for alpha in C.ALPHA_GRID:
                scores = []
                for k, (a, b) in enumerate(splits):
                    if factory is _knn_pipeline:
                        if k not in cache:
                            prep = factory(features, eps, alpha)[:-1].fit(train_df.iloc[a])
                            cache[k] = (prep.transform(train_df.iloc[a]),
                                        prep.transform(train_df.iloc[b]))
                        Za, Zb = cache[k]
                        model = HuberRegressor(epsilon=eps, alpha=alpha, max_iter=C.MAX_ITER)
                        pred = model.fit(Za, train_y[a]).predict(Zb)
                    else:
                        pred = fit_predict(train_df.iloc[a], train_y[a], train_df.iloc[b], eps, alpha)
                    scores.append(metrics(train_y[b], pred)["RMSE"])
                score = float(np.mean(scores))
                if best is None or score < best[0]:
                    best = (score, eps, alpha)
        pred = fit_predict(train_df, train_y, X.iloc[va], best[1], best[2])
        rows.append({"fold": fold, "epsilon": best[1], "alpha": best[2],
                     **metrics(y[va], pred),
                     "median_ae": float(np.median(np.abs(y[va] - pred))),
                     "max_prediction": float(np.max(pred))})
    return pd.DataFrame(rows)


def run_ablation(ctx):
    df, features, bad = ctx["df"], ctx["features"], ctx["bad_folds"]
    folds, summary = [], []
    full = None
    for name, (category, cols, factory, log_target) in variants(features).items():
        data = df
        if name == LOG_DIAG:            # changes two things, hence "diagnostic"
            data = df.copy()
            data[PM_HISTORY] = np.log1p(data[PM_HISTORY])
        res = evaluate(data, cols, factory, log_target)
        print(f"    {name:55s} RMSE={res.RMSE.mean():.3f}")
        folds.append(res.assign(model="Huber", category=category, variant=name,
                                n_features=len(cols)))
        if full is None:
            full = res
            saved = read_saved("results.csv")
            saved = saved[(saved.model == "Huber") & (saved.scheme == "temporal")]
            if np.max(np.abs(saved.RMSE.to_numpy() - res.RMSE.to_numpy())) > 1e-3:
                raise AssertionError("Full ablation model does not reproduce Part 2")
            continue
        delta = res.RMSE.to_numpy() - full.RMSE.to_numpy()      # paired by fold
        lo, hi = bootstrap_ci(delta)
        keep = ~res.fold.isin(bad).to_numpy()
        note = ""
        if np.allclose(delta[0], 0) and ("NO2" in name or "KNN" in name or "indicators" in name):
            note = "fold 0 has no gas data in training, so it cannot differ"
        if res.max_prediction.max() > 10 * df.pm25.max():
            note = ("diverges: expm1 extrapolates exponentially when a raw-scale PM2.5 "
                    "lag exceeds the training range; compare delta_median_ae")
        summary.append({
            "model": "Huber", "category": category, "variant": name, "scheme": "temporal",
            "n_features": len(cols), "full_rmse": full.RMSE.mean(),
            "ablated_rmse": res.RMSE.mean(), "delta_rmse": delta.mean(),
            "ci95_low": lo, "ci95_high": hi, "folds_worse": int((delta > 1e-9).sum()),
            "n_folds": len(delta), "delta_rmse_gap1_folds_only": delta[keep].mean(),
            "delta_mae": res.MAE.mean() - full.MAE.mean(),
            "delta_r2": res.R2.mean() - full.R2.mean(),
            "delta_median_ae": res.median_ae.mean() - full.median_ae.mean(), "note": note})
    return pd.DataFrame(summary), pd.concat(folds, ignore_index=True)


def validation_scheme_rows():
    """Validation-scheme ablation from the saved Part 2 scores (no retraining)."""
    res = read_saved("results.csv")
    rng = np.random.default_rng(C.SEED)
    rows = []
    for model, g in res.groupby("model", sort=False):
        base = g[g.scheme == "temporal"].RMSE.to_numpy()
        for scheme in ["spatial", "standard"]:
            x = g[g.scheme == scheme].RMSE.to_numpy()
            boot = (rng.choice(x, (C.N_BOOT, len(x))).mean(1)
                    - rng.choice(base, (C.N_BOOT, len(base))).mean(1))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({"model": model, "category": "validation_scheme",
                         "variant": SCHEME_LABEL[scheme], "scheme": scheme,
                         "full_rmse": base.mean(), "ablated_rmse": x.mean(),
                         "delta_rmse": x.mean() - base.mean(), "ci95_low": lo,
                         "ci95_high": hi, "n_folds": len(x),
                         "note": "reference is Temporal CV; unpaired (folds differ)"})
    return pd.DataFrame(rows)


def figure(table, folds):
    t = table[table.category != "validation_scheme"]
    diverged = t[t.delta_rmse.abs() > 100].variant.tolist()     # would flatten the axis
    t = t[~t.variant.isin(diverged)].reset_index(drop=True)
    full = folds[folds.variant == "Full model"].set_index("fold").RMSE
    fig, ax = plt.subplots(figsize=(10, 5))
    for y, r in t.iterrows():
        d = folds[folds.variant == r.variant].set_index("fold").RMSE - full
        ax.barh(y, r.delta_rmse, 0.55,
                color=COLOR["Huber"] if r.category == "feature_group" else "#9dc8f7")
        ax.plot([r.ci95_low, r.ci95_high], [y, y], color=INK, lw=1.2)
        ax.scatter(d, [y] * len(d), s=12, color=INK, alpha=0.55, zorder=3)
        ax.text(1.02, y, f"{r.delta_rmse:+.3f}", transform=ax.get_yaxis_transform(),
                va="center", color=MUTED)
    ax.set_yticks(range(len(t)), t.variant)
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xticks([-0.5, -0.1, -0.05, 0, 0.05, 0.1, 0.5, 1, 2])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.grid(axis="x")
    ax.set_xlabel("ΔRMSE = variant − full (µg/m³, symmetric log scale); positive = variant is worse")
    ax.set_title("Huber ablation, temporal CV (bar: mean, line: 95% CI, dots: folds)", loc="left")
    if diverged:
        ax.text(0, -0.19, "Not drawn (diverges, see ablation.csv): " + ", ".join(diverged),
                transform=ax.transAxes, color=MUTED, fontsize=8)
    save_figure(fig, "ablation", "ablation_delta_rmse.png")


def run(ctx):
    table, folds = run_ablation(ctx)
    table = pd.concat([table, validation_scheme_rows()], ignore_index=True)
    save(table, "ablation.csv")
    save(folds, "ablation_folds.csv")
    figure(table, folds)
