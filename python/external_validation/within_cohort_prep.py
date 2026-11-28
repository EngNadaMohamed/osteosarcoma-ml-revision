"""Within-cohort analysis, step 1 of 3: prepare the two external cohorts.

For GSE99671 and GSE253548 separately, this script
  * reads the expression data, sample labels and patient IDs,
  * applies the same RNA-quality filter as locked_pipeline_external.py
    (GSE253548 only: >= 1,000 genes with >= 10 counts),
  * keeps genes with CPM > 1 in at least 3 samples (label-free filter, as for
    GSE218035),
  * builds five patient-grouped folds (StratifiedGroupKFold, shuffle,
    random_state = 42), so that the samples of one patient are never split
    between training and validation.

Outputs (data/within_cohort/<cohort>/):
  counts.csv   genes x samples (integer counts for edgeR)
  samples.csv  sample, label (1 = tumour), patient, fold (validation fold)

Next: R/within_cohort_edger.R, then within_cohort_cv.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA = PROJECT_DIR / "data"
OUT = DATA / "within_cohort"

N_FOLDS, SEED = 5, 42
QC_MIN_GENES, QC_MIN_COUNT = 1000, 10      # same as locked_pipeline_external.py
CPM_MIN, MIN_SAMPLES = 1, 3                # same filter as GSE218035


def series_field(path, key):
    for line in open(path, encoding="utf-8", errors="ignore"):
        if line.startswith("!Sample_characteristics_ch1") and key in line:
            return [v.strip().strip('"').split(": ", 1)[1] for v in line.rstrip("\n").split("\t")[1:]]
    raise ValueError(f"{key} not found in {path}")


def series_titles(path):
    for line in open(path, encoding="utf-8", errors="ignore"):
        if line.startswith("!Sample_title"):
            return [v.strip().strip('"') for v in line.rstrip("\n").split("\t")[1:]]
    raise ValueError(f"titles not found in {path}")


def load_gse99671():
    d = DATA / "GSE99671"
    c = pd.read_csv(d / "GSE99671_Osteosarcoma_filecounts.txt", sep="\t", index_col=0)
    c = c.set_index("symbol").drop(columns="Chr")
    lab = series_field(d / "GSE99671_series_matrix.txt", "tumor:")
    titles = series_titles(d / "GSE99671_series_matrix.txt")
    keep = [i for i, t in enumerate(titles) if t.startswith("OS")]   # the 36 tissue samples
    lab = [lab[i] for i in keep]
    assert len(lab) == c.shape[1] and all(titles[i][:7] == col[:7] for i, col in zip(keep, c.columns))
    y = pd.Series([int(v == "TUMOR") for v in lab], index=c.columns)
    patient = pd.Series([col[:7] for col in c.columns], index=c.columns)
    return c, y, patient


def load_gse253548():
    d = DATA / "GSE253548"
    x = pd.read_excel(d / "GSE253548_NormCountsSalmonFFPEOS_12012024.xlsx", index_col=0)
    x.index = x.index.str.split(".").str[0]
    qc = (x >= QC_MIN_COUNT).sum(axis=0) >= QC_MIN_GENES            # before symbol mapping
    mp = pd.read_csv(d / "ensembl_to_symbol.csv").set_index("ENSEMBL")["SYMBOL"]
    x = x.loc[x.index.intersection(mp.index)]
    x.index = mp[x.index].values
    lab = series_field(d / "GSE253548_series_matrix.txt", "disease state:")
    y = pd.Series([int(v == "TUMOUR") for v in lab], index=x.columns)
    x, y = x.loc[:, qc], y[qc]
    patient = pd.Series([col[:11] for col in x.columns], index=x.columns)
    return x, y, patient


for name, loader in [("GSE99671", load_gse99671), ("GSE253548", load_gse253548)]:
    counts, y, patient = loader()
    counts = counts.groupby(level=0).sum().round().astype(int)       # integer counts for edgeR
    cpm = counts / counts.sum(axis=0) * 1e6
    counts = counts[(cpm > CPM_MIN).sum(axis=1) >= MIN_SAMPLES]

    fold = pd.Series(0, index=y.index)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for f, (_, va) in enumerate(splitter.split(counts.T, y, patient), start=1):
        fold.iloc[va] = f
    for f in range(1, N_FOLDS + 1):                                  # no patient in two folds
        tr, va = fold != f, fold == f
        assert not set(patient[tr]) & set(patient[va])

    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out / "counts.csv")
    pd.DataFrame({"label": y, "patient": patient, "fold": fold}).rename_axis("sample").to_csv(out / "samples.csv")
    print(f"{name}: {len(y)} samples ({int(y.sum())} tumour, {int((1 - y).sum())} normal), "
          f"{patient.nunique()} patients, {counts.shape[0]} genes after filtering")
    print("  samples per validation fold:", fold.value_counts().sort_index().to_dict())

print("\nSaved to:", OUT)
