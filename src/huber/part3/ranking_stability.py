"""Section 6.7: are the important features the same across folds, validation
schemes, models and explanation methods?"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.huber.explain import _compare
from .common import (LINEAR_MODELS, MODELS, SCHEMES, SCHEME_LABEL, save,
                     save_figure)

RHO_REF, TOP5_REF = 0.8, 0.6


def _row(model, kind, scheme, a_name, b_name, a, b):
    """Compare two importance vectors indexed by feature."""
    out = {"model": model, "comparison_type": kind, "scheme": scheme,
           "item_a": a_name, "item_b": b_name, **_compare(a, b)}
    # A top-k set is undefined when fewer than k features have positive importance
    used = min((a > 0).sum(), (b > 0).sum())
    for k in (3, 5):
        if used < k:
            out[f"jaccard_top{k}"] = np.nan
    if used < 3:
        out.update(spearman=np.nan, rho_above_0_8=None, top5_above_60pct=None,
                   interpretation="not assessable: model uses fewer than 3 features")
        return out
    rho_ok = bool(out["spearman"] > RHO_REF)
    top_ok = bool(out["jaccard_top5"] > TOP5_REF)
    out["rho_above_0_8"], out["top5_above_60pct"] = rho_ok, top_ok
    out["interpretation"] = {
        (True, True): "stable on both reference criteria",
        (True, False): "mixed: similar overall order, different top-5",
        (False, True): "mixed: similar top-5, different overall order",
        (False, False): "unstable on both reference criteria"}[(rho_ok, top_ok)]
    return out


def stability_table(imp, shap_imp):
    rows = []
    wide = imp.pivot_table(index="feature", columns=["model", "scheme", "fold"],
                           values="importance")
    mean = imp.groupby(["model", "scheme", "feature"])["importance"].mean()
    shap_wide = shap_imp.pivot_table(index="feature", columns=["model", "scheme", "fold"],
                                     values="mean_abs_shap")
    for model in MODELS:
        for s in SCHEMES:
            for i, j in combinations(range(5), 2):
                rows.append(_row(model, "across_folds", s, f"{s}_{i}", f"{s}_{j}",
                                 wide[(model, s, i)], wide[(model, s, j)]))
        for a, b in combinations(SCHEMES, 2):
            rows.append(_row(model, "across_schemes", "all", a, b,
                             mean[model, a], mean[model, b]))
    a, b = LINEAR_MODELS                       # same family: tuned vs default Huber
    for s in SCHEMES:
        for i in range(5):
            rows.append(_row(f"{a} vs {b}", "across_models", s, f"{a}:{s}_{i}",
                             f"{b}:{s}_{i}", wide[(a, s, i)], wide[(b, s, i)]))
    for model in LINEAR_MODELS:
        for s in SCHEMES:
            for i in range(5):
                rows.append(_row(model, "shap_vs_permutation", s, f"permutation:{s}_{i}",
                                 f"shap:{s}_{i}", wide[(model, s, i)],
                                 shap_wide[(model, s, i)]))
    return pd.DataFrame(rows)


def overview(table):
    g = table.groupby(["model", "comparison_type", "scheme"], sort=False)
    res = g.agg(n_pairs=("item_a", "size"), mean_spearman=("spearman", "mean"),
                min_spearman=("spearman", "min"), mean_jaccard_top3=("jaccard_top3", "mean"),
                mean_jaccard_top5=("jaccard_top5", "mean"),
                pairs_rho_above_0_8=("rho_above_0_8", lambda s: s.eq(True).sum()),
                pairs_top5_above_60pct=("top5_above_60pct", lambda s: s.eq(True).sum()))
    return res.reset_index()


def feature_consistency(imp):
    """How often each feature is in the top 5 over all 15 validation folds."""
    g = imp.assign(top5=(imp["rank"] <= 5) & (imp["importance"] > 0)).groupby(
        ["model", "feature"])
    res = g.agg(folds_in_top5=("top5", "sum"), best_rank=("rank", "min"),
                median_rank=("rank", "median"), worst_rank=("rank", "max"),
                mean_importance=("importance", "mean"),
                folds_non_positive=("importance", lambda s: (s <= 0).sum())).reset_index()
    res["share_in_top5"] = res["folds_in_top5"] / 15
    res["consistency"] = np.select(
        [res["share_in_top5"] >= 0.8, res["share_in_top5"] >= 0.2],
        ["consistently important", "changes with fold/scheme"], "rarely or never in top 5")
    return res.sort_values(["model", "folds_in_top5", "mean_importance"],
                           ascending=[True, False, False])


def figures(imp, table):
    blue = LinearSegmentedColormap.from_list("d", ["#dc3c3d", "#efefef", "#257de0"])
    for model in LINEAR_MODELS:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, s in zip(axes, SCHEMES):
            m = np.eye(5)
            g = table[(table.model == model) & (table.comparison_type == "across_folds")
                      & (table.scheme == s)]
            for r in g.itertuples():
                i, j = int(r.item_a[-1]), int(r.item_b[-1])
                m[i, j] = m[j, i] = r.spearman
            ax.imshow(m, cmap=blue, vmin=-1, vmax=1)
            for i in range(5):
                for j in range(5):
                    ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if abs(m[i, j]) > 0.6 else "#191919")
            ax.set_xticks(range(5))
            ax.set_yticks(range(5))
            ax.set_xlabel("Fold")
            ax.set_title(SCHEME_LABEL[s], loc="left")
        axes[0].set_ylabel("Fold")
        fig.suptitle(f"{model}: Spearman correlation of feature rankings between folds "
                     "(reference > 0.8)", x=0.01, ha="left", fontweight="bold")
        fig.tight_layout()
        save_figure(fig, "explainability", f"stability_heatmap_folds_{model}.png")

    ramp = LinearSegmentedColormap.from_list("s", ["#0e3d7e", "#257de0", "#9dc8f7", "#f4f8fe"])
    w = imp[imp.model == "Huber"].pivot_table(index="feature", columns=["scheme", "fold"],
                                              values="rank")
    w = w[[(s, f) for s in SCHEMES for f in range(5)]]
    w = w.loc[w.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.imshow(w.values, cmap=ramp, aspect="auto", vmin=1, vmax=len(w))
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            v = int(w.values[i, j])
            ax.text(j, i, v, ha="center", va="center", fontsize=7,
                    color="white" if v <= 7 else "#191919")
    ax.set_yticks(range(len(w)), w.index)
    ax.set_xticks(range(15), [f"{f}" for _ in SCHEMES for f in range(5)])
    for x, s in zip([2, 7, 12], SCHEMES):
        ax.text(x, -1.1, SCHEME_LABEL[s], ha="center", fontweight="bold")
    for x in (4.5, 9.5):
        ax.axvline(x, color="white", lw=4)
    ax.set_xlabel("Fold")
    ax.set_title("Huber: permutation-importance rank in every fold (1 = most important)",
                 loc="left", pad=28)
    save_figure(fig, "explainability", "rank_heatmap_Huber.png")


def run(ctx):
    table = stability_table(ctx["importance"], ctx["shap_importance"])
    save(table, "ranking_stability.csv")
    save(overview(table), "ranking_stability_overview.csv")
    save(feature_consistency(ctx["importance"]), "feature_consistency.csv")
    figures(ctx["importance"], table)
