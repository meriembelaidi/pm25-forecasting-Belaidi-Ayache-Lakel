"""Section 7: descriptive statistics, paired tests and optimism gaps."""
from itertools import combinations, product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.huber import config as C
from src.huber.model import bootstrap_ci
from .common import (COLOR, INK, MODELS, MUTED, SCHEMES, SCHEME_LABEL,
                     read_saved, save, save_figure)

ALPHA = 0.05
N_PERM = 10_000
N_BLOCK_BOOT = 2_000
SENSITIVITY = "temporal_gap1_only"


def fold_metrics(bad_folds):
    """Saved Part 2 fold scores, plus a copy of temporal CV without the folds
    that break the 1-day gap (sensitivity analysis, never the primary one)."""
    res = read_saved("results.csv")[["model", "scheme", "fold", "RMSE", "MAE",
                                     "R2", "MAPE"]]
    sens = res[(res["scheme"] == "temporal") & ~res["fold"].isin(bad_folds)]
    return pd.concat([res, sens.assign(scheme=SENSITIVITY)], ignore_index=True)


def descriptive(folds):
    rows = []
    for (model, scheme), g in folds.groupby(["model", "scheme"], sort=False):
        for m in ["RMSE", "MAE", "R2", "MAPE"]:
            v = g[m].to_numpy()
            lo, hi = bootstrap_ci(v)
            rows.append({"model": model, "scheme": scheme, "metric": m,
                         "n_folds": len(v), "mean": v.mean(), "std": v.std(ddof=1),
                         "ci95_low": lo, "ci95_high": hi,
                         # CV is meaningless for R2 (mean can be near or below 0)
                         "cv_percent": np.nan if m == "R2"
                         else 100 * v.std(ddof=1) / v.mean()})
    return pd.DataFrame(rows)


def _all_signs(n):
    return np.array(list(product([1.0, -1.0], repeat=n)))


def wilcoxon_exact(diff):
    """Two-sided exact Wilcoxon signed-rank test. Zero differences are dropped,
    tied |differences| get average ranks. Returns (W, p, r, rank_biserial, n)."""
    d = np.asarray(diff, float)
    d = d[~np.isclose(d, 0.0, atol=1e-12, rtol=0)]
    n = len(d)
    if n < 2:
        return np.nan, np.nan, np.nan, np.nan, n
    ranks = rankdata(np.abs(d))
    w_plus = ranks[d > 0].sum()
    mu = ranks.sum() / 2
    null = ((_all_signs(n) > 0) * ranks).sum(axis=1)
    p = np.mean(np.abs(null - mu) >= abs(w_plus - mu) - 1e-9)
    z = (w_plus - mu) / np.sqrt(np.sum(ranks ** 2) / 4)
    biserial = (w_plus - (ranks.sum() - w_plus)) / ranks.sum()
    return min(w_plus, ranks.sum() - w_plus), p, abs(z) / np.sqrt(n), biserial, n


def sign_flip_permutation(diff):
    """Paired permutation test on the mean difference. With few folds every one
    of the 2^n sign patterns is enumerated, which is exact (better than sampling)."""
    d = np.asarray(diff, float)
    if len(d) < 2 or np.allclose(d, 0):
        return np.nan, 0
    if 2 ** len(d) <= N_PERM:
        signs = _all_signs(len(d))
    else:
        rng = np.random.default_rng(C.SEED)
        signs = rng.choice([1.0, -1.0], size=(N_PERM, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float(np.mean(null >= abs(d.mean()) - 1e-12)), len(signs)


def holm(p_values):
    p = np.asarray(p_values, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok], kind="stable")]
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(order) - k) * p[i])
        out[i] = min(1.0, running)
    return out


def _interpret(a, b, metric, diff, mean_b, wins, n, p_holm, p_min):
    better, worse = (a, b) if diff.mean() < 0 else (b, a)
    k = wins if diff.mean() < 0 else n - wins
    text = (f"{better} has lower mean {metric} than {worse} by "
            f"{abs(diff.mean()):.3f} ug/m3 ({100 * abs(diff.mean()) / mean_b:.1f}%), "
            f"better in {k}/{n} folds. ")
    if p_holm < ALPHA:
        return text + "Significant after Holm, but based on very few folds."
    text += "Not significant after Holm."
    if p_min >= ALPHA:
        text += (f" With n={n} the smallest possible two-sided p is {p_min:.4f}, "
                 "so this test cannot reach 0.05: this is not evidence of no difference.")
    return text


def paired_comparisons(folds):
    rows = []
    for metric in ["RMSE", "MAE"]:
        wide = folds.pivot_table(index=["scheme", "fold"], columns="model", values=metric)
        for scheme in SCHEMES + [SENSITIVITY]:
            g = wide.loc[scheme]                       # same folds for both models
            for a, b in combinations(MODELS, 2):
                pair = g[[a, b]].dropna()
                diff = (pair[a] - pair[b]).to_numpy()
                n = len(diff)
                lo, hi = bootstrap_ci(diff)
                w, p, r, rb, n_nonzero = wilcoxon_exact(diff)
                p_perm, n_perm = sign_flip_permutation(diff)
                family = (f"{metric}_sensitivity" if scheme == SENSITIVITY
                          else f"{metric}_{'primary' if metric == 'RMSE' else 'secondary'}")
                rows.append({
                    "model_a": a, "model_b": b, "scheme": scheme, "metric": metric,
                    "n_folds": n, "n_nonzero_diffs": n_nonzero,
                    "mean_a": pair[a].mean(), "mean_b": pair[b].mean(),
                    "mean_diff_a_minus_b": diff.mean(),
                    "ci95_low": lo, "ci95_high": hi,
                    "folds_a_better": int((diff < 0).sum()),
                    "wilcoxon_W": w, "p_wilcoxon_raw": p,
                    "p_permutation_raw": p_perm, "n_permutations": n_perm,
                    "min_attainable_p": 2 / 2 ** n_nonzero if n_nonzero else np.nan,
                    "effect_size_r": r, "rank_biserial": rb, "holm_family": family})
    res = pd.DataFrame(rows)
    for col, raw in [("p_wilcoxon_holm", "p_wilcoxon_raw"),
                     ("p_permutation_holm", "p_permutation_raw")]:
        res[col] = res.groupby("holm_family")[raw].transform(holm)
    res["significant_0.05"] = res["p_wilcoxon_holm"] < ALPHA
    res["interpretation"] = [
        _interpret(r.model_a, r.model_b, r.metric, np.array([r.mean_diff_a_minus_b]),
                   r.mean_b if r.mean_diff_a_minus_b < 0 else r.mean_a,
                   r.folds_a_better, r.n_folds, r.p_wilcoxon_holm, r.min_attainable_p)
        for r in res.itertuples()]
    return res


def row_level_permutation(df, preds):
    """SUPPLEMENTARY. Permutation test on pooled validation rows: the two models'
    errors are swapped for whole calendar dates. It asks a narrower question than
    the fold test (these fitted models on these rows) and ignores correlation
    between days, so its p-values are optimistic."""
    rng = np.random.default_rng(C.SEED)
    rows = []
    for scheme in SCHEMES:
        p = preds[preds["scheme"] == scheme]
        wide = p.pivot_table(index="row_id", columns="model", values="y_pred")
        y = p.drop_duplicates("row_id").set_index("row_id")["y_true"].loc[wide.index]
        day = pd.factorize(df.set_index("row_id").loc[wide.index, "date"])[0]
        size = np.bincount(day)
        sse = {m: np.bincount(day, weights=(y - wide[m]) ** 2) for m in MODELS}
        for a, b in combinations(MODELS, 2):
            def gap(sa, sb, count):
                return np.sqrt(sa.sum(-1) / count) - np.sqrt(sb.sum(-1) / count)
            obs = gap(sse[a], sse[b], size.sum())
            exceed = 0
            for _ in range(N_PERM):
                swap = rng.random(len(size)) < 0.5
                stat = gap(np.where(swap, sse[b], sse[a]),
                           np.where(swap, sse[a], sse[b]), size.sum())
                exceed += abs(stat) >= abs(obs)
            boot = []
            for _ in range(N_BLOCK_BOOT):
                i = rng.integers(0, len(size), len(size))
                boot.append(gap(sse[a][i], sse[b][i], size[i].sum()))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({"model_a": a, "model_b": b, "scheme": scheme,
                         "n_rows": int(size.sum()), "n_date_blocks": len(size),
                         "pooled_rmse_diff_a_minus_b": obs, "ci95_low": lo,
                         "ci95_high": hi, "p_permutation_raw": (exceed + 1) / (N_PERM + 1),
                         "n_permutations": N_PERM})
    res = pd.DataFrame(rows)
    res["p_permutation_holm"] = holm(res["p_permutation_raw"])
    return res


def optimism_gaps(folds):
    """Random K-Fold RMSE minus temporal / spatial RMSE. Folds of different
    schemes do NOT correspond, so the CI resamples each scheme independently."""
    rng = np.random.default_rng(C.SEED)

    def scores(model, scheme):
        return folds.loc[(folds["model"] == model) & (folds["scheme"] == scheme),
                         "RMSE"].to_numpy()

    rows = []
    for model in MODELS:
        rand = scores(model, "standard")
        for other in ["temporal", "spatial", SENSITIVITY]:
            x = scores(model, other)
            boot = (rng.choice(rand, (C.N_BOOT, len(rand))).mean(1)
                    - rng.choice(x, (C.N_BOOT, len(x))).mean(1))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            gap = rand.mean() - x.mean()
            direction = ("random CV reports LOWER error (optimistic)" if gap < 0
                         else "random CV reports HIGHER error (not optimistic)")
            if lo < 0 < hi:
                direction += "; the interval includes 0, so the sign is uncertain"
            rows.append({"model": model, "gap": f"random_minus_{other}",
                         "rmse_random": rand.mean(), "rmse_other": x.mean(),
                         "gap_rmse": gap, "ci95_low": lo, "ci95_high": hi,
                         "interpretation": direction})
    return pd.DataFrame(rows)


def figures(folds, comp, gaps):
    offsets = {m: o for m, o in zip(MODELS, [-0.22, 0.0, 0.22])}

    # mean RMSE with bootstrap CI
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for m in MODELS:
        for x, s in enumerate(SCHEMES):
            v = folds[(folds["model"] == m) & (folds["scheme"] == s)]["RMSE"]
            lo, hi = bootstrap_ci(v)
            ax.errorbar(x + offsets[m], v.mean(), yerr=[[v.mean() - lo], [hi - v.mean()]],
                        fmt="o", ms=7, lw=2, capsize=3, color=COLOR[m],
                        label=m if x == 0 else None)
            ax.scatter([x + offsets[m] + 0.07] * len(v), v, s=10, color=COLOR[m], alpha=0.45)
    ax.set_xticks(range(3), [SCHEME_LABEL[s] for s in SCHEMES])
    ax.set_ylabel("RMSE (µg/m³)")
    ax.set_title("Mean RMSE, 95% bootstrap CI (small dots: folds)", loc="left")
    ax.grid(axis="y")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    save_figure(fig, "statistical_testing", "rmse_mean_ci.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, s in zip(axes, SCHEMES):
        for m in MODELS:
            g = folds[(folds["model"] == m) & (folds["scheme"] == s)]
            ax.plot(g["fold"], g["RMSE"], marker="o", lw=2, color=COLOR[m], label=m)
        ax.set_title(SCHEME_LABEL[s], loc="left")
        ax.set_xlabel("Fold")
        ax.set_xticks(range(5))
        ax.grid(axis="y")
    axes[0].set_ylabel("RMSE (µg/m³)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, 0.0))
    save_figure(fig, "statistical_testing", "rmse_per_fold.png")

    # forest plot of paired differences
    sub = comp[(comp["metric"] == "RMSE") & (comp["scheme"] != SENSITIVITY)].reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for y, r in sub.iterrows():
        ax.plot([r["ci95_low"], r["ci95_high"]], [y, y], color=INK, lw=2)
        ax.plot(r["mean_diff_a_minus_b"], y, "o", color=INK, ms=7)
        ax.text(1.02, y, f"p={r['p_wilcoxon_raw']:.4f}  Holm={r['p_wilcoxon_holm']:.3f}",
                transform=ax.get_yaxis_transform(), va="center", color=MUTED)
    ax.set_yticks(range(len(sub)), [f"{SCHEME_LABEL[r.scheme]}: {r.model_a} − {r.model_b}"
                                    for r in sub.itertuples()])
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, ls="--", lw=1)
    ax.grid(axis="x")
    ax.set_xlabel("Mean paired RMSE difference (µg/m³); negative = first model better")
    ax.set_title("Paired fold differences with 95% bootstrap CI (n=5)", loc="left")
    save_figure(fig, "statistical_testing", "paired_differences.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, other in zip(axes, ["temporal", "spatial"]):
        g = gaps[gaps["gap"] == f"random_minus_{other}"].reset_index(drop=True)
        for x, r in g.iterrows():
            ax.bar(x, r["gap_rmse"], 0.55, color=COLOR[r["model"]])
            ax.errorbar(x, r["gap_rmse"], color=INK, capsize=3, lw=1,
                        yerr=[[r["gap_rmse"] - r["ci95_low"]], [r["ci95_high"] - r["gap_rmse"]]])
            ax.annotate(f"{r['gap_rmse']:+.3f}", (x, r["gap_rmse"]), xytext=(17, 3),
                        textcoords="offset points", color=INK, ha="left", fontsize=8)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(range(3), g["model"])
        ax.set_title(f"Random − {SCHEME_LABEL[other]}", loc="left")
        ax.grid(axis="y")
    axes[0].set_ylabel("RMSE gap (µg/m³); negative = optimistic")
    save_figure(fig, "statistical_testing", "optimism_gaps.png")


def run(ctx):
    folds = fold_metrics(ctx["bad_folds"])
    comp = paired_comparisons(folds)
    gaps = optimism_gaps(folds)
    save(folds, "fold_metrics.csv")
    save(descriptive(folds), "descriptive_statistics.csv")
    save(comp, "comparisons.csv")
    save(row_level_permutation(ctx["df"], ctx["preds"]), "comparisons_row_level.csv")
    save(gaps, "optimism_gaps.csv")
    figures(folds, comp, gaps)
