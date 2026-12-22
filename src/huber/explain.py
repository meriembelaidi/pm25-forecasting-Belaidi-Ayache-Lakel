"""Section 6.7: global importance, ranking stability and local explanations."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from src.huber import config as C
from .model import make_pipeline


def permutation_table(df, features, fitted):
    """Mandatory: permutation importance on every VALIDATION fold.
    importance = increase in RMSE when the feature is shuffled."""
    X, y = df[features], df["pm25"].to_numpy()
    frames = []
    for (scheme, fold), (pipe, _, va, _) in fitted.items():
        r = permutation_importance(pipe, X.iloc[va], y[va],
                                   scoring="neg_root_mean_squared_error",
                                   n_repeats=C.N_PERM_REPEATS, random_state=C.SEED)
        f = pd.DataFrame({"model": "Huber", "scheme": scheme, "fold": fold,
                          "feature": features, "importance": r.importances_mean,
                          "importance_std": r.importances_std,
                          "std_coefficient": pipe.named_steps["model"].coef_})
        f["rank"] = f["importance"].rank(ascending=False, method="min").astype(int)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def _compare(a, b):
    """Spearman rho of two full rankings and Jaccard overlap of top-3 / top-5."""
    out = {"spearman": spearmanr(a, b.loc[a.index]).correlation}
    for k in (3, 5):
        s, t = set(a.nlargest(k).index), set(b.nlargest(k).index)
        out[f"jaccard_top{k}"] = len(s & t) / len(s | t)
    return out


def ranking_stability(imp):
    wide = imp.pivot_table(index="feature", columns=["scheme", "fold"],
                           values="importance")
    rows = []
    # across folds of the same scheme (reference: rho > 0.8)
    for scheme in C.SCHEMES:
        for i, j in combinations(wide[scheme].columns, 2):
            rows.append({"level": "across_folds", "a": f"{scheme}_{i}",
                         "b": f"{scheme}_{j}",
                         **_compare(wide[scheme][i], wide[scheme][j])})
    # across validation schemes (reference: top-5 overlap > 60%)
    mean = imp.pivot_table(index="feature", columns="scheme", values="importance")
    for a, b in combinations(C.SCHEMES, 2):
        rows.append({"level": "across_schemes", "a": a, "b": b,
                     **_compare(mean[a], mean[b])})
    res = pd.DataFrame(rows)
    res["rho_above_0.8"] = res["spearman"] > 0.8
    res["top5_above_60pct"] = res["jaccard_top5"] > 0.6
    return res


def coefficient_ci(df, features, params):
    """Standardised coefficients with a bootstrap over whole DATES (rows of one
    day are correlated, so they are resampled together)."""
    dev = df[df["date"].dt.year < C.TEST_YEAR].reset_index(drop=True)
    X, y = dev[features], dev["pm25"].to_numpy()
    groups = list(dev.groupby("date").indices.values())
    rng = np.random.default_rng(C.SEED)

    main = make_pipeline(**params).fit(X, y)
    boot = []
    for _ in range(C.N_BOOT_COEF):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        boot.append(make_pipeline(**params).fit(X.iloc[idx], y[idx])
                    .named_steps["model"].coef_)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    res = pd.DataFrame({"feature": features,
                        "std_coefficient": main.named_steps["model"].coef_,
                        "ci95_low": lo, "ci95_high": hi})
    return res.sort_values("std_coefficient", key=abs, ascending=False)


def local_cases(df, features, fitted, oof):
    """One typical day per concentration level + the largest error, taken from
    temporal CV predictions (never from the test year).
    For a linear model: prediction = intercept + sum(coef * scaled value)."""
    t = oof[oof["scheme"] == "temporal"].copy()
    t["abs_err"] = (t["y_true"] - t["y_pred"]).abs()
    levels = {"low (<10)": (0, 10), "medium (10-25)": (10, 25),
              "high (25-50)": (25, 50), "extreme (>50)": (50, np.inf)}
    cases = {}
    for name, (lo, hi) in levels.items():
        g = t[(t["y_true"] >= lo) & (t["y_true"] < hi)]
        if len(g):   # representative = median error within the level
            cases[name] = g.sort_values("abs_err").iloc[len(g) // 2]
    cases["largest error"] = t.loc[t["abs_err"].idxmax()]

    rows = []
    for name, c in cases.items():
        pipe = fitted[("temporal", int(c["fold"]))][0]
        x = df.iloc[[int(c["row_id"])]]
        contrib = pipe[:-1].transform(x[features])[0] * pipe.named_steps["model"].coef_
        for j in np.argsort(-np.abs(contrib))[:5]:     # 5 strongest contributions
            rows.append({"case": name, "row_id": int(c["row_id"]),
                         "date": x["date"].iloc[0].date(),
                         "sensor_name": x["sensor_name"].iloc[0],
                         "observed": c["y_true"], "predicted": c["y_pred"],
                         "intercept": pipe.named_steps["model"].intercept_,
                         "feature": features[j],
                         "feature_value": x[features[j]].iloc[0],
                         "contribution": contrib[j]})
    return pd.DataFrame(rows)
