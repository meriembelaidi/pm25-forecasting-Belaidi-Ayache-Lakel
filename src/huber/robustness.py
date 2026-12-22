"""Sections 6.4.2 and 6.4.3: training-set size, station errors, future test year."""
import matplotlib
matplotlib.use("Agg")                 # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.huber import config as C
from .model import make_pipeline, metrics


def learning_curve(df, features, fitted):
    """Keep the MOST RECENT x% of each temporal training window (chronological
    order, directly before the validation block)."""
    X, y = df[features], df["pm25"].to_numpy()
    rows = []
    for (scheme, fold), (_, tr, va, best) in fitted.items():
        if scheme != "temporal":
            continue
        tr = tr[np.argsort(df["date"].to_numpy()[tr], kind="stable")]
        for frac in C.TRAIN_FRACTIONS:
            sub = tr[-int(round(frac * len(tr))):]
            pipe = make_pipeline(best["epsilon"], best["alpha"]).fit(X.iloc[sub], y[sub])
            rows.append({"fold": fold, "fraction": frac, "n_train": len(sub),
                         **metrics(y[va], pipe.predict(X.iloc[va]))})
    res = pd.DataFrame(rows)

    mean = res.groupby("fraction")["RMSE"].mean()
    # Plateau: first size after which no larger size improves RMSE by 5% or more
    plateau = next((f for f in mean.index
                    if (mean[f] - mean[mean.index >= f].min()) / mean[f] < 0.05), None)

    plt.figure(figsize=(6, 4))
    plt.errorbar(mean.index * 100, mean, yerr=res.groupby("fraction")["RMSE"].std(),
                 marker="o", capsize=3)
    if plateau is not None:
        plt.axvline(plateau * 100, ls="--", c="grey", label=f"plateau: {plateau:.0%}")
        plt.legend()
    plt.xlabel("Training data used (%)")
    plt.ylabel("RMSE (µg/m³)")
    plt.title("Huber: sensitivity to training-set size")
    _save("learning_curve.png")
    return res, plateau


def spatial_fold_ci(df, oof):
    """6.4.3: metrics and 95% bootstrap CI INSIDE each spatial fold.
    Whole stations are resampled, because rows of one station are correlated."""
    m = oof[oof["scheme"] == "spatial"].merge(df[["row_id", "id"]], on="row_id")
    rng = np.random.default_rng(C.SEED)
    rows = []
    for fold, g in m.groupby("fold"):
        y, p = g["y_true"].to_numpy(), g["y_pred"].to_numpy()
        stations = list(g.groupby("id").indices.values())
        boot = []
        for _ in range(C.N_BOOT_STATION):
            pick = rng.integers(0, len(stations), len(stations))
            idx = np.concatenate([stations[i] for i in pick])
            boot.append(metrics(y[idx], p[idx]))
        boot = pd.DataFrame(boot)
        for name, value in metrics(y, p).items():
            lo, hi = np.percentile(boot[name], [2.5, 97.5])
            rows.append({"fold": fold, "n_stations": len(stations), "metric": name,
                         "value": value, "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def station_errors(df, oof):
    """Station-level errors from the spatial CV predictions (unseen stations)."""
    m = oof[oof["scheme"] == "spatial"].merge(
        df[["row_id", "id", "sensor_name", "latitude", "longitude"]], on="row_id")
    res = (m.assign(sq=(m["y_true"] - m["y_pred"]) ** 2)
            .groupby(["id", "sensor_name"])
            .agg(n=("sq", "size"), RMSE=("sq", lambda s: np.sqrt(s.mean())),
                 latitude=("latitude", "median"), longitude=("longitude", "median"))
            .reset_index())
    plt.figure(figsize=(7, 5))
    sc = plt.scatter(res["longitude"], res["latitude"], c=res["RMSE"], cmap="viridis")
    plt.colorbar(sc, label="RMSE (µg/m³)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Spatial CV error by station")
    _save("station_error_map.png")
    return res


def final_test(df, features, params):
    """Run ONCE, after every choice is frozen: fit before 2025, test on 2025."""
    dev = df[df["date"].dt.year < C.TEST_YEAR]
    test = df[df["date"].dt.year == C.TEST_YEAR].copy()
    pipe = make_pipeline(**params).fit(dev[features], dev["pm25"])
    test["pred"] = pipe.predict(test[features])

    overall = pd.DataFrame([{"model": "Huber", **params, "n": len(test),
                             **metrics(test["pm25"], test["pred"])}])
    monthly = pd.DataFrame(
        [{"month": mo, "n": len(g), **metrics(g["pm25"], g["pred"])}
         for mo, g in test.groupby(test["date"].dt.month)])
    plt.figure(figsize=(7, 4))
    plt.bar(monthly["month"], monthly["RMSE"])
    plt.xticks(range(1, 13))
    plt.xlabel(f"Month of {C.TEST_YEAR}")
    plt.ylabel("RMSE (µg/m³)")
    plt.title("Huber: monthly error on the independent test year")
    _save("test_monthly_rmse.png")
    return overall, monthly


def _save(name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / name, dpi=200)
    plt.close()
