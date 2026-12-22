"""Every setting of the Huber experiment (Part 6) lives in this file."""
from src.config import PROJECT_ROOT, RESULTS_DIR, FIGURES_DIR, SEED

# >>>  group number (project section 9.3: results/BXX-YY/)
GROUP_ID = "G3"
OUT_DIR = RESULTS_DIR / GROUP_ID
FIG_DIR = FIGURES_DIR / "huber"

# >>> DECIDE AS A TEAM (section 5.3.4)
#  "forecast": predict day t using only information up to day t-1 (+ calendar).
#              Past PM2.5 is allowed.
#  "nowcast" : predict day t using same-day weather/satellite data.
#              Past PM2.5 is NOT allowed.
SCENARIO = "forecast"

# Section 6.5: search space, fixed BEFORE looking at any result
EPSILON_GRID = [1.1, 1.35, 1.5, 2.0]
ALPHA_GRID = [1e-5, 1e-4, 1e-3, 1e-2]          # 4 x 4 = 16 evaluations (< 50)
DEFAULT_PARAMS = {"epsilon": 1.35, "alpha": 1e-4}  # section 6.6 starting point
# The suggested max_iter=100 can stop before convergence; we raise it and report it.
MAX_ITER = 1000

INNER_SPLITS = 3            # inner folds used for tuning inside each training fold
STABILITY_TOL = 0.05        # "stable" if a neighbour changes RMSE by less than 5%
N_BOOT = 10_000             # bootstrap resamples for confidence intervals
N_BOOT_STATION = 2000       # station resamples inside each spatial fold
N_BOOT_COEF = 200           # refits for coefficient confidence intervals
N_PERM_REPEATS = 10         # permutation-importance repetitions
TRAIN_FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]
TEST_YEAR = 2025
SCHEMES = ["temporal", "spatial", "standard"]   # "standard" = random K-Fold
