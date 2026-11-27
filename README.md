# Neurodevelopment-R
# Transcriptomic Analysis & Machine Learning Pipeline for SZ vs HC Classification
This repository contains a complete R workflow for schizophrenia (SZ) vs healthy control (HC) transcriptome analysis, including GSVA enrichment, differential expression, multi-model classification, model evaluation and SHAP interpretation.

## Pipeline Overview
The script is divided into three major sequential modules:
1. **GSVA**: Gene set variation analysis for custom gene sets
2. **limma**: Differential expression analysis using `limma + edgeR` on raw count matrix
3. **ML**: Train and compare multiple classification models, generate performance metrics, diagnostic plots and SHAP explainability figures.

## Run order
1. limma.R   : raw counts + phenotype -> DEG list
2. GSVA.R    : counts + nine-gene set -> GSVA scores
3. ML.R      : GSVA scores + labels -> CV models, AUC, SHAP
# Inputs expected: <count_matrix.tsv>, <phenotype.tsv>
# Data: raw data not public (ethics/consent); available on request from corresponding author.

## Dependency
Install required packages before running:
```r
# Bioconductor
if (!require("BiocManager", quietly = TRUE)) install.packages("BiocManager")
BiocManager::install(c("GSVA", "GSEABase", "limma", "edgeR"))

# CRAN
install.packages(c("caret", "pROC", "ggplot2", "shapviz", "kernelshap",
                   "dplyr", "rmda", "catboost", "lightgbm", "DALEX",
                   "gridExtra", "tidyr", "fastshap"))
