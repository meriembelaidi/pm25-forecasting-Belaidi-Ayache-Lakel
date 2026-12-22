"""Pipeline, metrics, confidence intervals and leak-free hyperparameter search."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.huber import config as C


def make_pipeline(epsilon, alpha):
    """Imputer and scaler are inside the Pipeline, so they are fitted on the
    training rows only (section 5.3)."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("model", HuberRegressor(epsilon=epsilon, alpha=alpha, max_iter=C.MAX_ITER)),
    ])


def metrics(y_true, y_pred):
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y - p
    return {
        "RMSE": np.sqrt(np.mean(err ** 2)),              # primary metric (6.3)
        "MAE": np.mean(np.abs(err)),
        "R2": 1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2),
        # Cleaning guarantees y > 0, but small y still inflates MAPE: interpret with care
        "MAPE": 100 * np.mean(np.abs(err / y)),
    }


def bootstrap_ci(values, seed=C.SEED):
    """95% percentile bootstrap CI of the mean of the fold scores."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(C.N_BOOT, len(v)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def inner_splits(train_df, scheme):
    """Split a TRAINING fold again, imitating the outer scheme."""
    if scheme == "temporal":
        # split the unique dates so that one day is never on both sides
        dates = np.sort(train_df["date"].unique())
        tscv = TimeSeriesSplit(n_splits=C.INNER_SPLITS, gap=1)
        return [(np.flatnonzero(train_df["date"].isin(dates[a])),
                 np.flatnonzero(train_df["date"].isin(dates[b])))
                for a, b in tscv.split(dates)]
    if scheme == "spatial":
        return list(GroupKFold(C.INNER_SPLITS).split(train_df, groups=train_df["id"]))
    return list(KFold(C.INNER_SPLITS, shuffle=True, random_state=C.SEED).split(train_df))


def grid_search(df, features, splits):
    """Exhaustive grid search. Returns the configurations sorted by mean RMSE."""
    X, y = df[features], df["pm25"].to_numpy()
    results = []
    for eps in C.EPSILON_GRID:
        for alpha in C.ALPHA_GRID:
            scores = []
            for tr, va in splits:
                pipe = make_pipeline(eps, alpha).fit(X.iloc[tr], y[tr])
                scores.append(metrics(y[va], pipe.predict(X.iloc[va]))["RMSE"])
            results.append({"epsilon": eps, "alpha": alpha,
                            "RMSE": float(np.mean(scores)),
                            "RMSE_std": float(np.std(scores, ddof=1))})
    return sorted(results, key=lambda r: r["RMSE"])
