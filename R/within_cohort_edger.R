# Within-cohort analysis, step 2 of 3: edgeR on the training samples of each fold.
# Run from the project root (open Revision_Reviewer_final.Rproj in RStudio first),
# after python/external_validation/within_cohort_prep.py.
#
# Same edgeR settings as R/edger_result.R (normLibSizes, estimateDisp,
# glmQLFit, glmQLFTest), run separately within GSE99671 and GSE253548.
# Output: data/within_cohort/<cohort>/Fold_<k>_edgeR_results.csv

library(edgeR)

for (cohort in c("GSE99671", "GSE253548")) {
  base    <- file.path("data", "within_cohort", cohort)
  counts  <- read.csv(file.path(base, "counts.csv"), row.names = 1, check.names = FALSE)
  samples <- read.csv(file.path(base, "samples.csv"), row.names = 1, check.names = FALSE)
  counts  <- counts[, rownames(samples)]

  for (f in sort(unique(samples$fold))) {
    tr <- rownames(samples)[samples$fold != f]               # training samples only
    g  <- factor(ifelse(samples[tr, "label"] == 1, "Tumour", "Normal"),
                 levels = c("Normal", "Tumour"))

    dge    <- DGEList(counts = counts[, tr], group = g)
    dge    <- normLibSizes(dge)
    design <- model.matrix(~ g)
    dge    <- estimateDisp(dge, design)
    fit    <- glmQLFit(dge, design)
    res    <- glmQLFTest(fit, coef = 2)                       # Tumour vs Normal
    tab    <- topTags(res, n = Inf)$table

    write.csv(tab, file.path(base, paste0("Fold_", f, "_edgeR_results.csv")))
    cat(cohort, "fold", f, "| train:", length(tr),
        "| FDR < 0.05:", sum(tab$FDR < 0.05),
        "| FDR < 0.05 and |log2FC| > 1:", sum(tab$FDR < 0.05 & abs(tab$logFC) > 1), "\n")
  }
}
cat("\nDone\n")
