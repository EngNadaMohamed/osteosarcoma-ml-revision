"""Within-cohort analysis, step 3 of 3: the 31 configurations within each cohort.

Uses the folds from within_cohort_prep.py and the per-fold edgeR results from
R/within_cohort_edger.R. For each cohort (GSE99671, GSE253548) and each fold:
  * candidate genes: the top 80 genes ranked by edgeR p-value among genes with
    |log2FC| > 1 (training samples only). When at least 80 genes pass
    FDR < 0.05, these are the top 80 DEGs at FDR < 0.05 and |log2FC| > 1; the
    number passing FDR < 0.05 is reported for every fold.
  * features: log2(CPM + 1)
  * StandardScaler, SelectKBest (k = 10) and the 31 configurations fitted on
    the training samples only; fixed threshold 0.5, tumour = positive class.

This measures whether a tumour-versus-normal signal can be learned within each
cohort. It is NOT an external validation of the models trained on GSE218035
(see locked_pipeline_external.py).

Outputs (data/within_cohort/<cohort>/): per_fold.csv, predictions.csv,
summary.csv, genes_per_fold.csv
"""
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "python" / "revision_fold_grouped"))
from train_model_clean_id import build_combination, get_model_pool  # noqa: E402

warnings.filterwarnings("ignore")

DATA = PROJECT_DIR / "data" / "within_cohort"
N_TOP, K_BEST, FDR_CUT, LOGFC_CUT, THRESHOLD = 80, 10, 0.05, 1, 0.5
MUSCLE = ["MYH1", "MYH2", "MYH7", "DES", "MYL1", "MYLPF", "TNNT3",
          "TNNI2", "MYOD1", "MYOG", "MB", "TTN"]

pool = get_model_pool()
combos = [c for s in range(1, len(pool) + 1) for c in combinations(pool.items(), s)]
pd.set_option("display.width", 200)

for cohort in ["GSE99671", "GSE253548"]:
    base = DATA / cohort
    counts = pd.read_csv(base / "counts.csv", index_col=0)
    samples = pd.read_csv(base / "samples.csv", index_col=0)
    counts = counts[samples.index]
    X = np.log2(counts / counts.sum(axis=0) * 1e6 + 1)
    y, fold = samples["label"], samples["fold"]

    rows, preds, gene_rows = [], [], []
    for f in sorted(fold.unique()):
        tr, va = samples.index[fold != f], samples.index[fold == f]
        tab = pd.read_csv(base / f"Fold_{f}_edgeR_results.csv", index_col=0)
        cand = tab[tab["logFC"].abs() > LOGFC_CUT].sort_values("PValue")
        genes = [g for g in cand.index[:N_TOP] if g in X.index]
        n_fdr = int(((tab["FDR"] < FDR_CUT) & (tab["logFC"].abs() > LOGFC_CUT)).sum())

        sel = SelectKBest(f_classif, k=K_BEST).fit(X.loc[genes, tr].T, y[tr])
        top10 = [g for g, s in zip(genes, sel.get_support()) if s]
        gene_rows.append({"Fold": f, "DEGs_FDR_and_logFC": n_fdr, "Genes_used": len(genes),
                          "Genes_used_passing_FDR": int((cand.loc[genes, "FDR"] < FDR_CUT).sum()),
                          "Pct_up_in_tumour": round(100 * (cand.loc[genes, "logFC"] > 0).mean(), 1),
                          "Muscle_markers_in_genes_used": ", ".join(g for g in MUSCLE if g in genes),
                          "Top10_SelectKBest": ", ".join(top10)})

        Xtr, Xva = X.loc[genes, tr].T, X.loc[genes, va].T
        for combo in combos:
            name = " + ".join(n.upper() for n, _ in combo)
            m = build_combination(combo, k_best=K_BEST).fit(Xtr, y[tr])
            p = m.predict_proba(Xva)[:, list(m.classes_).index(1)]
            yp = (p >= THRESHOLD).astype(int)
            rows.append({"Fold": f, "Model": name,
                         "AUC": roc_auc_score(y[va], p) if y[va].nunique() == 2 else np.nan,
                         "F1": f1_score(y[va], yp, zero_division=0),
                         "BalAcc": balanced_accuracy_score(y[va], yp)})
            preds += [{"Model": name, "Sample": s, "y": a, "p": q} for s, a, q in zip(va, y[va], p)]
        print(f"{cohort} fold {f}: train {len(tr)}, validation {len(va)}, "
              f"DEGs (FDR < 0.05, |log2FC| > 1) = {n_fdr}, genes used = {len(genes)}", flush=True)

    res, pr, genes_df = pd.DataFrame(rows), pd.DataFrame(preds), pd.DataFrame(gene_rows)
    pooled = pr.groupby("Model").apply(lambda d: roc_auc_score(d.y, d.p), include_groups=False)
    summ = res.groupby("Model")[["AUC", "F1", "BalAcc"]].mean().add_prefix("Mean_fold_")
    summ["Pooled_OOF_AUC"] = pooled
    res.to_csv(base / "per_fold.csv", index=False)
    pr.to_csv(base / "predictions.csv", index=False)
    summ.round(4).to_csv(base / "summary.csv")
    genes_df.to_csv(base / "genes_per_fold.csv", index=False)

    print(f"\n=== {cohort}: {len(y)} samples ({int(y.sum())} tumour), "
          f"{samples['patient'].nunique()} patients ===")
    print(genes_df[["Fold", "DEGs_FDR_and_logFC", "Genes_used", "Genes_used_passing_FDR",
                    "Pct_up_in_tumour", "Muscle_markers_in_genes_used"]].to_string(index=False))
    print("\nAcross the 31 configurations (min / median / max):")
    print(summ.agg(["min", "median", "max"]).round(3).to_string())
    print("\nTop-10 genes chosen by SelectKBest in each training fold:")
    for _, r in genes_df.iterrows():
        print(f"  fold {r.Fold}: {r.Top10_SelectKBest}")
    print()

print("Saved to:", DATA)
