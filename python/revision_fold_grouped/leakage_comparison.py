"""Reviewer 1, Question 1: how do the results change when differential expression is done
within each training fold instead of once on all samples?

Runs the SAME pipeline as main_id.py (same patient-grouped folds, same 31 configurations,
same SelectKBest k = 10) twice:
  * "Original (leaky)":  the 80 candidate genes come from edgeR on ALL 36 samples
                         (FDR < 0.05, |log2FC| > 6, top 80 by FDR) and are used in every fold;
  * "Revised":           the 80 candidate genes come from edgeR on the training samples of each fold
                         (the fold-specific files in data/Edger_result_grouped_6).
The only difference between the two runs is where the differential expression analysis is done.

Put this file in the same folder as main_id.py and press Run.
Output: data/revision_fold_results/leakage_comparison.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from train_model_clean_id import evaluate_all_combinations

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA = PROJECT_DIR / "data"
FOLD_ROOT = DATA / "revision_folds_grouped"
DEG_ROOT = DATA / "Edger_result_grouped_6"
OUT = DATA / "revision_fold_results"
N_FOLDS = 5


def find_all_samples_edger():
    hits = sorted(DATA.rglob("edgeR_all_samples_results.csv"))
    if not hits:
        raise FileNotFoundError(
            "edgeR_all_samples_results.csv not found under data/. Run descriptive_figures.R first.")
    print("All-samples edgeR file:", hits[0])
    return pd.read_csv(hits[0], index_col=0)


def top80(table):
    t = table[(table["FDR"] < 0.05) & (table["logFC"].abs() > 6)]
    return t.sort_values(["FDR", "PValue"]).index.astype(str).tolist()[:80]


def encode(series):
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().all() and set(num.unique()).issubset({0, 1}):
        return num.astype(int)
    out = []
    for v in series.astype(str).str.lower().str.strip():
        if "osteosarcoma" in v or "cancer" in v or "tumor" in v:
            out.append(1)
        elif "normal" in v:
            out.append(0)
        else:
            raise ValueError("Unrecognized label: %s" % v)
    return pd.Series(out, index=series.index, dtype=int)


def load_fold(k, genes):
    d = FOLD_ROOT / ("fold_%d" % k)
    if not d.exists():
        d = [p for p in FOLD_ROOT.iterdir() if p.is_dir() and p.name.lower() == "fold_%d" % k][0]
    tc = pd.read_csv(d / "training_counts.csv", index_col=0)
    tm = pd.read_csv(d / "training_meta.csv", index_col=0)
    vc = pd.read_csv(d / "validation_counts.csv", index_col=0)
    vm = pd.read_csv(d / "validation_meta.csv", index_col=0)
    for df in (tc, tm, vc, vm):
        df.index = df.index.astype(str); df.columns = df.columns.astype(str)
    tm, vm = tm.loc[tc.columns], vm.loc[vc.columns]
    genes = [g for g in genes if g in tc.index and g in vc.index]
    Xt = np.log2(tc.loc[genes].T + 1)
    Xv = np.log2(vc.loc[genes].T + 1)
    keep = Xt.columns[Xt.nunique() > 1]
    Xt, Xv = Xt.loc[:, keep], Xv.loc[:, keep]
    col = "source_name" if "source_name" in tm.columns else "label"
    return Xt, encode(tm.loc[Xt.index, col]), Xv, encode(vm.loc[Xv.index, col])


def run(name, genes_for_fold):
    rows = []
    for k in range(1, N_FOLDS + 1):
        Xt, yt, Xv, yv = load_fold(k, genes_for_fold(k))
        print("%s | fold %d | genes used: %d" % (name, k, Xt.shape[1]))
        rows += evaluate_all_combinations(Xt, yt, Xv, yv, k, k_best=10)
    long = pd.DataFrame(rows)
    return long.groupby("Model").agg(F1=("F1", "mean"), AUC=("AUC", "mean")).add_prefix(name + "_")


def main():
    all_genes = top80(find_all_samples_edger())
    print("Original (leaky) candidate genes from all 36 samples:", len(all_genes))

    def fold_genes(k):
        t = pd.read_csv(DEG_ROOT / ("Fold_%d_DEGs.csv" % k), index_col=0)
        return t.sort_values(["FDR", "PValue"]).index.astype(str).tolist()[:80]

    shared = [len(set(all_genes) & set(fold_genes(k))) for k in range(1, N_FOLDS + 1)]
    print("Genes shared between the all-sample list and each fold's list:", shared)

    leaky = run("Original", lambda k: all_genes)
    revised = run("Revised", fold_genes)
    res = leaky.join(revised)
    res["Diff_AUC"] = res["Revised_AUC"] - res["Original_AUC"]
    res["Diff_F1"] = res["Revised_F1"] - res["Original_F1"]
    res = res.round(3).sort_values("Revised_AUC", ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "leakage_comparison.csv")
    print(res.to_string())
    print("\nMedian across the 31 configurations:")
    print(res.median().round(3).to_string())
    print("\nSaved:", OUT / "leakage_comparison.csv")


if __name__ == "__main__":
    main()





