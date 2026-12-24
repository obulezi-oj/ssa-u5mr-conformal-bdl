# Calibrated Uncertainty for Subnational Under-5 Mortality Targeting in Sub-Saharan Africa (SDG 3.2)

An end-to-end R modeling pipeline for predicting and quantifying uncertainty in Under-5 Mortality Rates (U5MR, deaths per 1,000 live births) across Sub-Saharan Africa (2000–2025). The workflow combines a **5-seed heteroscedastic Bayesian Deep Learning (BDL) ensemble**, **spatial Gaussian Process (GP) residual smoothing**, and **logit-space conformal prediction** to guarantee valid, probability-bounded prediction intervals strictly within $(0, 1000)$.

---

## Key Features

- **Logit-Space Conformal Prediction:** Formulates targets on the logit scale ($\text{logit}(q_5)$ where $q_5 = \text{U5MR}/1000$) to ensure zero negative or out-of-range bounds across Global, Spatially-Weighted, Mondrian Regional, and Conformalized Quantile Regression (CQR) intervals.
- **5-Seed Heteroscedastic BDL Ensemble + Spatial GP:** Trains an ensemble of PyTorch (`torch`) neural networks with MC Dropout and heteroscedastic Gaussian NLL loss, decomposed into epistemic and aleatoric uncertainty, followed by high-rank spatial GP residual smoothing ($k = 60$) verified via Moran's $I$.
- **Live Data Ingestion & Auto-Detection:** Pulls World Bank API indicators (SDG 3.2 U5MR, neonatal mortality, DPT3 immunization, WASH, electricity, rural share, GDP per capita, female literacy, physicians) for 47 Sub-Saharan African countries and Meta Relative Wealth Index (RWI) summaries via the HDX CKAN API. Automatically detects and harmonizes any local DHS/IHME `.csv`, `.xlsx`, `.xls`, or `.dta` file placed in the project directory (falling back to the World Bank panel if none is found).
- **Comprehensive Validation & Explainability:** Benchmarks OLS, Elastic Net, GAMLSS, Random Forest, QRF, and BDL+GP alongside multi-modal feature ablations, Leave-One-Region-Out (LORO) and Leave-One-Country-Out (LOCO) domain-shift cross-validation, `iml` permutation importance & ALE curves, and adaptive bisquare Geographically Weighted Regression (GWR).
- **SDG 3.2 Policy Triage:** Simulates risk-sensitive health intervention targeting (top 30% highest-mortality units) comparing point estimates against upper 90% Mondrian conformal bounds, and flags the top 15% highest-uncertainty units for active surveillance.
- **Automated Publication Outputs:** Exports **38 CSV summary tables** and **38 high-resolution (300 DPI) figures** including a master synthesis plate (`Fig_38_SSA_U5MR_Master_Synthesis_Plate.png`).

---

## Prerequisites

- **R** (>= 4.1 recommended)
- **Internet connection** on the first run (to install missing CRAN packages, download the LibTorch backend for `torch`, and cache World Bank / HDX API data).
- **Required R packages** (auto-installed by the script if missing):
  `tidyverse`, `jsonlite`, `data.table`, `readxl`, `haven`, `janitor`, `sf`, `ranger`, `glmnet`, `mgcv`, `gamlss`, `torch`, `spdep`, `iml`, `sp`, `GWmodel`, `patchwork`, `ggsci`, `scales`, `viridis`, `Metrics`

*(Note: `httr2` is intentionally avoided to prevent `rlang.dll` lock issues on Windows.)*

---

## Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/ssa-u5mr-conformal-bdl.git
   cd ssa-u5mr-conformal-bdl
