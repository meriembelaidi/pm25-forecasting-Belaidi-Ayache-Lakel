"""Section 6.7: permutation importance, linear coefficients and linear SHAP."""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.splits import load_shared_folds
from src.huber import config as C
from src.huber.explain import coefficient_ci
from .common import (COLOR, INK, LINEAR_MODELS, MODELS, MUTED, SCHEMES,
                     SCHEME_LABEL, final_params, read_saved, save, save_figure)


def permutation_table(ctx):
    """Increase in validation RMSE when one feature is shuffled."""
    df, features = ctx["df"], ctx["features"]
    y = df["pm25"].to_numpy()
    frames, cost = [], []
    for model in MODELS:
        t0 = time.perf_counter()
        for scheme in SCHEMES:
            for fold, (_, va) in enumerate(load_shared_folds(scheme)):
                r = permutation_importance(
                    ctx["fitted"][(model, scheme, fold)], df[features].iloc[va], y[va],
                    scoring="neg_root_mean_squared_error",
                    n_repeats=C.N_PERM_REPEATS, random_state=C.SEED)
                f = pd.DataFrame({"model": model, "scheme": scheme, "fold": fold,
                                  "feature": features, "importance": r.importances_mean,
                                  "importance_std": r.importances_std,
                                  "n_validation": len(va)})
                f["rank"] = f["importance"].rank(ascending=False, method="min").astype(int)
                frames.append(f)
        cost.append({"model": model, "method": "permutation_importance",
                     "time_s": time.perf_counter() - t0,
                     "n_folds": 15, "note": f"{C.N_PERM_REPEATS} repeats per feature"})
    return pd.concat(frames, ignore_index=True), cost


def check_against_part2(imp):
    """The Huber values must agree with the file Part 2 saved."""
    old = read_saved("feature_importance.csv")
    m = imp[imp["model"] == "Huber"].merge(old, on=["scheme", "fold", "feature"],
                                           suffixes=("", "_part2"))
    diff = float(np.max(np.abs(m["importance"] - m["importance_part2"])))
    if len(m) != len(old) or diff > 1e-3:
        raise AssertionError(f"Permutation importance differs from Part 2 by {diff:.2e}")
    return diff


def summarise_importance(imp, value="importance"):
    g = imp.assign(top5=(imp["rank"] <= 5) & (imp[value] > 0)).groupby(
        ["model", "scheme", "feature"], sort=False)
    res = g.agg(mean_importance=(value, "mean"), std_importance=(value, "std"),
                mean_fold_rank=("rank", "mean"), folds_in_top5=("top5", "sum")).reset_index()
    res["rank_of_mean"] = res.groupby(["model", "scheme"])["mean_importance"].rank(
        ascending=False, method="min").astype(int)
    return res.sort_values(["model", "scheme", "rank_of_mean"])


def shap_table(ctx):
    """Exact SHAP values of a linear model with a training-fold background:
    phi_j = coef_j * (z_j - mean_train(z_j)). No sampling and no extra package."""
    df, features = ctx["df"], ctx["features"]
    frames, values, cost, max_residual = [], {}, [], 0.0
    for model in LINEAR_MODELS:
        t0 = time.perf_counter()
        for scheme in SCHEMES:
            for fold, (tr, va) in enumerate(load_shared_folds(scheme)):
                pipe = ctx["fitted"][(model, scheme, fold)]
                coef = pipe.named_steps["model"].coef_
                z_tr = pipe[:-1].transform(df[features].iloc[tr])
                z_va = pipe[:-1].transform(df[features].iloc[va])
                phi = (z_va - z_tr.mean(axis=0)) * coef
                base = pipe.predict(df[features].iloc[tr]).mean()
                residual = np.max(np.abs(base + phi.sum(axis=1)
                                         - pipe.predict(df[features].iloc[va])))
                max_residual = max(max_residual, float(residual))
                values[(model, scheme, fold)] = (phi, z_va)
                f = pd.DataFrame({"model": model, "scheme": scheme, "fold": fold,
                                  "feature": features,
                                  "mean_abs_shap": np.abs(phi).mean(axis=0),
                                  "mean_shap": phi.mean(axis=0)})
                f["rank"] = f["mean_abs_shap"].rank(ascending=False, method="min").astype(int)
                frames.append(f)
        cost.append({"model": model, "method": "linear_SHAP",
                     "time_s": time.perf_counter() - t0, "n_folds": 15,
                     "note": "closed form; assumes independent features"})
    if max_residual > 1e-8:
        raise AssertionError(f"SHAP values do not add up to predictions: {max_residual}")
    return pd.concat(frames, ignore_index=True), values, cost


def coefficient_table(ctx):
    """Standardised coefficients of the final development-set fit, with a
    date-block bootstrap (reuses Part 2's coefficient_ci) and fold sign checks."""
    df, features = ctx["df"], ctx["features"]
    dev = df[df["date"].dt.year < C.TEST_YEAR]
    tables = []
    for model, params in [("Huber", final_params()), ("Huber_default", C.DEFAULT_PARAMS)]:
        t = coefficient_ci(df, features, params)
        folds = np.array([p.named_steps["model"].coef_
                          for (m, _, _), p in ctx["fitted"].items() if m == model])
        fold_df = pd.DataFrame({"feature": features,
                                "folds_positive": (folds > 0).sum(axis=0),
                                "folds_negative": (folds < 0).sum(axis=0)})
        from src.huber.model import make_pipeline
        scaler = make_pipeline(**params).fit(dev[features], dev["pm25"]).named_steps["scaler"]
        scale = dict(zip(features, scaler.scale_))
        t = t.merge(fold_df, on="feature")
        t.insert(0, "model", model)
        t["direction"] = np.where(t["std_coefficient"] > 0, "positive", "negative")
        t["rank"] = t["std_coefficient"].abs().rank(ascending=False, method="min").astype(int)
        t["ci_excludes_zero"] = (t["ci95_low"] > 0) | (t["ci95_high"] < 0)
        # change in prediction (ug/m3) per one raw unit of the (imputed) feature
        t["coefficient_per_raw_unit"] = t["std_coefficient"] / t["feature"].map(scale)
        t["n_bootstrap"] = C.N_BOOT_COEF
        tables.append(t.sort_values("rank"))
    return pd.concat(tables, ignore_index=True)


def figures(ctx, imp, shap_imp, shap_values, coefs):
    features = ctx["features"]
    for model in MODELS:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
        for ax, scheme in zip(axes, SCHEMES):
            g = imp[(imp["model"] == model) & (imp["scheme"] == scheme)]
            top = g.groupby("feature")["importance"].mean().nlargest(8)
            if model == "Persistence":
                top = top[top > 0]
            ax.barh(range(len(top)), top.values, 0.6, color=COLOR[model])
            for y, f in enumerate(top.index):
                v = g[g["feature"] == f]["importance"]
                ax.scatter(v, [y] * len(v), s=12, color=INK, alpha=0.6, zorder=3)
            ax.set_yticks(range(len(top)), top.index)
            ax.set_ylim(max(len(top), 8) - 0.5, -0.5)
            ax.set_title(SCHEME_LABEL[scheme], loc="left")
            ax.set_xlabel("RMSE increase (µg/m³)")
            ax.grid(axis="x")
        fig.suptitle(f"{model}: permutation importance on validation folds "
                     "(bar: mean, dots: folds)", x=0.01, ha="left", fontweight="bold")
        fig.tight_layout()
        save_figure(fig, "explainability", f"permutation_importance_{model}.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
    order = coefs[coefs["model"] == "Huber"].sort_values("rank")["feature"].tolist()
    for ax, model in zip(axes, LINEAR_MODELS):
        t = coefs[coefs["model"] == model].set_index("feature").loc[order]
        for y, r in enumerate(t.itertuples()):
            ax.plot([r.ci95_low, r.ci95_high], [y, y], color=COLOR[model], lw=2)
            ax.plot(r.std_coefficient, y, "o", color=COLOR[model], ms=6)
        ax.axvline(0, color=MUTED, ls="--", lw=1)
        ax.set_yticks(range(len(order)), order)
        ax.set_title(model, loc="left")
        ax.set_xlabel("Standardised coefficient (µg/m³ per 1 SD)")
        ax.grid(axis="x")
    axes[0].invert_yaxis()
    fig.suptitle("Coefficients with 95% date-block bootstrap CI (development set)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "explainability", "linear_coefficients.png")

    # SHAP beeswarm-style plot, pooled temporal validation folds of the tuned model
    phi = np.vstack([shap_values[("Huber", "temporal", f)][0] for f in range(5)])
    z = np.vstack([shap_values[("Huber", "temporal", f)][1] for f in range(5)])
    order = np.argsort(-np.abs(phi).mean(axis=0))[:10]
    rng = np.random.default_rng(C.SEED)
    pick = rng.choice(len(phi), min(3000, len(phi)), replace=False)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("d", ["#257de0", "#c2c2c2", "#dc3c3d"])
    fig, ax = plt.subplots(figsize=(8, 5))
    for y, j in enumerate(order):
        sc = ax.scatter(phi[pick, j], y + rng.normal(0, 0.09, len(pick)), s=5,
                        c=np.clip(z[pick, j], -2, 2), cmap=cmap, vmin=-2, vmax=2)
    ax.set_yticks(range(len(order)), [features[j] for j in order])
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xscale("symlog", linthresh=2)
    ax.set_xlabel("SHAP value (µg/m³, symmetric log scale)")
    ax.set_title("Huber: SHAP on temporal validation rows", loc="left")
    fig.colorbar(sc, ax=ax, label="Feature value (standardised, clipped to ±2)")
    save_figure(fig, "explainability", "shap_summary_Huber_temporal.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, scheme in zip(axes, SCHEMES):
        p = imp[(imp.model == "Huber") & (imp.scheme == scheme)].groupby("feature")["importance"].mean()
        s = shap_imp[(shap_imp.model == "Huber") & (shap_imp.scheme == scheme)].groupby("feature")["mean_abs_shap"].mean()
        rp, rs = p.rank(ascending=False), s.loc[p.index].rank(ascending=False)
        ax.plot([1, len(p)], [1, len(p)], color=MUTED, ls="--", lw=1)
        ax.scatter(rp, rs, s=36, color=COLOR["Huber"])
        for f in rp.index[(rp <= 3) | (rs <= 3)]:
            ax.annotate(f, (rp[f], rs[f]), fontsize=7, xytext=(4, -3), textcoords="offset points")
        ax.set_title(f"{SCHEME_LABEL[scheme]} (ρ={rp.corr(rs):.2f})", loc="left")
        ax.set_xlabel("Permutation rank")
        ax.grid()
    axes[0].set_ylabel("SHAP rank")
    save_figure(fig, "explainability", "shap_vs_permutation_Huber.png")


def run(ctx):
    imp, cost_p = permutation_table(ctx)
    diff = check_against_part2(imp)
    print(f"  Huber permutation importance matches Part 2 (max diff {diff:.1e})")
    shap_imp, shap_values, cost_s = shap_table(ctx)
    coefs = coefficient_table(ctx)
    save(imp, "feature_importance.csv")
    save(summarise_importance(imp), "feature_importance_summary.csv")
    save(shap_imp, "shap_importance.csv")
    save(coefs, "linear_coefficients.csv")
    save(pd.DataFrame(cost_p + cost_s), "explainability_cost.csv")
    figures(ctx, imp, shap_imp, shap_values, coefs)
    ctx["importance"], ctx["shap_importance"], ctx["shap_values"] = imp, shap_imp, shap_values
