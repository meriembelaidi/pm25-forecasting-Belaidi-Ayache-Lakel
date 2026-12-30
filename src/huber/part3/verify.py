"""Independent checks of the Part 3 outputs (re-read from disk)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from src.splits import load_shared_folds
from .common import FIG_ROOT, MODELS, OUT_DIR, SCHEMES


def _read(name):
    return pd.read_csv(OUT_DIR / name, encoding="utf-8")


def run(ctx, ablation_ran=True):
    done = []

    def check(condition, text):
        if not condition:
            raise AssertionError(f"Verification failed: {text}")
        done.append({"check": text, "passed": True})

    check(ctx["checks"].abs_diff.max() < 1e-4, "refitted models reproduce saved Part 2 RMSE")
    check(ctx["checks"].max_prediction_diff.max() < 1e-3, "refitted Huber reproduces saved predictions")

    folds, comp = _read("fold_metrics.csv"), _read("comparisons.csv")
    for r in comp.itertuples():
        g = folds[folds.scheme == r.scheme].pivot(index="fold", columns="model", values=r.metric)
        d = g[r.model_a] - g[r.model_b]
        assert len(d) == r.n_folds and np.isclose(d.mean(), r.mean_diff_a_minus_b)
        assert np.isclose(wilcoxon(d, method="exact").pvalue, r.p_wilcoxon_raw)
    check(True, "comparisons pair the same folds; Wilcoxon p-values agree with SciPy")
    check((comp.p_wilcoxon_holm >= comp.p_wilcoxon_raw - 1e-12).all(), "Holm never lowers a p-value")

    imp = _read("feature_importance.csv")
    for s in SCHEMES:
        for f, (tr, va) in enumerate(load_shared_folds(s)):
            assert not set(tr) & set(va)
            assert (imp[(imp.scheme == s) & (imp.fold == f)].n_validation == len(va)).all()
    check(len(imp) == len(MODELS) * 15 * len(ctx["features"]),
          "importance covers every model, fold and feature, on validation rows")

    stab = _read("ranking_stability.csv")
    a = imp[(imp.model == "Huber") & (imp.scheme == "temporal")].pivot(
        index="feature", columns="fold", values="importance")
    row = stab[(stab.model == "Huber") & (stab.item_a == "temporal_0") & (stab.item_b == "temporal_1")].iloc[0]
    top = [set(a[i].nlargest(5).index) for i in (0, 1)]
    check(np.isclose(row.spearman, spearmanr(a[0], a[1]).correlation)
          and np.isclose(row.jaccard_top5, len(top[0] & top[1]) / len(top[0] | top[1])),
          "stability values recomputed from feature_importance.csv")

    loc = _read("local_explanations.csv")
    y = ctx["df"].set_index("row_id").pm25
    check(np.allclose(loc.actual_pm25, y.loc[loc.row_id]), "local cases use the true observed values")
    check(ctx["df"].set_index("row_id").loc[loc.row_id, "date"].dt.year.max() < 2025,
          "no 2025 test row used in local explanations")

    if ablation_ran:
        abl = _read("ablation.csv")
        check(np.allclose(abl.delta_rmse, abl.ablated_rmse - abl.full_rmse),
              "ablation delta = ablated - full")
    figs = list(FIG_ROOT.rglob("*.png"))
    check(len(figs) >= (15 if ablation_ran else 14) and all(p.stat().st_size > 10_000 for p in figs), "all figures written")
    return pd.DataFrame(done)
