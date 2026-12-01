"""Permutation-test figure (Figure 4).

Reads the output folder of the permutation test and computes the number of
permutations, the p-values and the observed value from the files themselves.

Usage: press Run in PyCharm (default folder data/perm_out_grouped_within_patient),
or give another folder:  python python/figures/make_fig_within.py data/<folder>
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

ROOT = Path(__file__).resolve().parents[2]          # project root (works with the PyCharm Run button)
DATA = ROOT / "data"
PERM = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "perm_out_grouped_within_patient"
if not PERM.is_absolute():
    PERM = ROOT / PERM
if not (PERM / "perm_null_best_AUC.csv").exists():
    print("Permutation files not found in:", PERM)
    print("Folders in data/ that contain perm_null_best_AUC.csv:")
    for f in sorted(DATA.rglob("perm_null_best_AUC.csv")):
        print("   ", f.parent.relative_to(ROOT), "| permutations:", len(pd.read_csv(f)))
    sys.exit(1)
OUT = DATA / "figures"
OUT.mkdir(parents=True, exist_ok=True)

null = pd.read_csv(PERM / "perm_null_best_AUC.csv").iloc[:, 1].values
pm = pd.read_csv(PERM / "perm_per_model_pvalues.csv")
n = len(null)

# observed best-of-31 mean AUC and its empirical p-value, computed from the files
obs_auc = pm.loc[pm.Metric == "AUC", "Real"].max()
p_best = (1 + np.sum(null >= obs_auc - 1e-12)) / (1 + n)


def fmt_p(values):
    values = np.round(np.asarray(values, dtype=float), 4)
    lo, hi = values.min(), values.max()
    return "all p = %.4f" % lo if lo == hi else "p = %.4f–%.4f" % (lo, hi)


NULLC, REALC = "#9AA5B1", "#C2410C"
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})

a = ax[0]
a.hist(null, bins=np.arange(0.3, 1.025, 0.025), color=NULLC, edgecolor="white")
q95 = np.quantile(null, .95)
a.axvline(obs_auc, color=REALC, lw=2)
a.axvline(q95, color="#334155", ls="--", lw=1)
a.text(obs_auc - 0.01, a.get_ylim()[1] * 0.95, "Observed\nAUC = %.2f" % obs_auc, ha="right", va="top", color=REALC)
a.text(q95 - 0.01, a.get_ylim()[1] * 0.72, "95th pct\n%.2f" % q95, ha="right", color="#334155")
a.set_xlabel("Best-of-31 mean AUC (permuted labels)")
a.set_ylabel("Permutations (n = %d)" % n)
a.set_title("A  Null distribution, best of 31 configurations\np = %.4f" % p_best, loc="left", fontsize=10)

b = ax[1]
for i, m in enumerate(["AUC", "BalAcc", "F1"]):
    d = pm[pm.Metric == m]
    y = np.full(len(d), i) + np.random.default_rng(0).uniform(-.18, .18, len(d))
    b.errorbar(d.Null_mean, y, xerr=d.Null_sd, fmt="o", ms=3, color=NULLC, elinewidth=.6, alpha=.8,
               label="Permuted (mean ± SD)" if i == 0 else None)
    b.scatter(d.Real, y, s=14, color=REALC, zorder=3, label="Observed" if i == 0 else None)
b.set_yticks([0, 1, 2])
b.set_yticklabels(["AUC", "Balanced\naccuracy", "F1"])
b.invert_yaxis()
b.set_xlim(0.3, 1.05)
b.set_xlabel("Score (mean over 5 patient-grouped folds)")
b.axvline(0.5, color="#CBD5E1", lw=.8, zorder=0)
b.set_title("B  Each of the 31 configurations: observed vs permuted\n" + fmt_p(pm.p_value), loc="left", fontsize=10)
b.legend(frameon=False, loc="lower left", fontsize=8)

fig.tight_layout()
fig.savefig(OUT / "Figure_permutation_test_within_patient.png", dpi=300)
fig.savefig(OUT / "Figure_permutation_test_within_patient.pdf")
print("Permutations:", n, "| observed best AUC: %.3f | p = %.4f" % (obs_auc, p_best))
print("Saved:", OUT / "Figure_permutation_test_within_patient.pdf")



