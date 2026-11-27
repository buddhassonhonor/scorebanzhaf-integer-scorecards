# ScoreBanzhaf: Exact Amortized Bidirectional Deconvolution for Signed Integer Scorecards

Reproducible code, benchmark evaluation pipelines, summary tables, and figure-generation scripts for **ScoreBanzhaf** and **Block-ScoreBanzhaf** (exact global, multi-threshold, local interventional, pairwise interaction, and mutually exclusive one-hot categorical block Banzhaf attribution on signed integer risk scorecards).

## Overview

- **Core Solver (`experiments/ml_20261126/evaluate.py`)**: Implements sign canonicalization, $\mathcal{O}(dW)$ Bidirectional Contractive Deconvolution (BCD, $\rho_i \le 1$), division-free Prefix-Suffix DP tree ($\mathcal{O}(dW\log d)$), closed-form local interventional attribution, exact $\mathcal{O}(d^2 W)$ Grabisch--Roubens pairwise interactions, Hamming-incremental cohort updates, and comparisons against exhaustive enumeration, Naive-DP, unidirectional forward division, Monte Carlo Banzhaf (MSR), and Kernel Banzhaf across 10 UCI/ProPublica tabular benchmarks (50 stratified splits) plus the 4-site Heart Disease covariate-shift audit.
- **Extended Suite (`experiments/scorecard_extensions.py`)**: Implements Rouch\'e-guided Hybrid Contractive/PS-DP **Block-ScoreBanzhaf** for mutually exclusive one-hot categorical blocks, end-to-end **RiskSLIM-MILP** (CVXPY+HiGHS) and **FasterRisk**-style ($L_0$ coordinate-descent + star-ray rounding) scorecard fitting, Exact 2D-DP Shapley, KernelSHAP, Exact Owen / Banzhaf--Owen values, Quota-Pruned DP, Hamming sparsity sweeps, and weight-span quantization experiments.
- **Figure Generation (`experiments/ml_20261126/plot_figures.py`, `experiments/plot_extensions.py`)**: Generates all publication figures (`figures/fig1_*` through `figures/fig5_*`).
- **Original Harness (`src/harnesses/subset_sum_banzhaf_scorecard_attribution_harness.py`)**: Reference subset-sum scorecard attribution harness.

## Requirements

Install core Python dependencies:

```bash
pip install -r requirements.txt
```

Additional packages used by the extended experimental suite: `scikit-learn`, `matplotlib`, `cvxpy`, `highspy`.

## Public Datasets

All ten tabular benchmarks are publicly available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu) and [ProPublica COMPAS](https://github.com/propublica/compas-analysis):
- Adult, Bank Marketing, German Credit, Heart Disease (4 hospital cohorts), BUPA Liver Disorders, Cervical Cancer Risk Factors, Thyroid Disease, Arrhythmia, Hill-Valley, and COMPAS Two-Year Recidivism.

Place dataset files under the paths configured in `experiments/ml_20261126/evaluate.py` and `experiments/scorecard_extensions.py` before running from scratch, or inspect the precomputed summary CSV/JSON outputs in `experiments/extensions_results/`.

## Reproduction

```bash
python experiments/ml_20261126/evaluate.py
python experiments/ml_20261126/plot_figures.py
python experiments/scorecard_extensions.py
python experiments/plot_extensions.py
```

## License

Released under the MIT License for academic reproducibility.
