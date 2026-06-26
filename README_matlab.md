# MATLAB Code — Execution Guide

## Requirements

| Requirement | Version | Toolboxes Required |
|---|---|---|
| MATLAB | R2021a or later | Statistics and Machine Learning Toolbox, Deep Learning Toolbox (for Neural Network model) |
| Data file | — | `data/DataFull.xlsx` must be present in the MATLAB working directory or path set accordingly |

To check your MATLAB toolboxes:
```matlab
ver
```

---

## File Inventory and Execution Order

Run the scripts strictly in the order listed below. Each script saves a `.mat` workspace that the next script loads. **Never skip a step.** All scripts read exclusively from `data/DataFull.xlsx`; no synthetic data is generated at any point.

---

### Step 1 — Phase 1: White-Box Foundation
**File:** `phase1_whitebox/Perovskite_WhiteBox_Final.m`

**Purpose:** Builds Ridge, Lasso, and ElasticNet regression models on the 15 physics features. Establishes the regularised linear baseline.

**Runtime:** ~5–10 minutes (800 bootstrap resamples)

**Key operations:**
- Reads `DataFull.xlsx` sheets using `readmatrix()` (required because column I has a numeric header)
- Extracts targets (columns E–H) and physics features (columns J–X)
- Removes NaN rows automatically
- Z-score standardises features using **training statistics only** (no leakage into test)
- Searches λ ∈ [10⁻⁶, 10²] (200 values) via 5-fold CV for each target
- For ElasticNet: additionally searches α ∈ [0.05, 0.95] (19 values)
- Runs 800 bootstrap resamples to assess ElasticNet α stability

**Outputs saved:**
- `WhiteBox_Results.mat` — workspace for Step 2
- `Table_Performance.csv`, `Table_Coefficients.csv`, `Table_Kernels.csv`
- `Table_Bootstrap.csv`, `Table_Predictions_Test.csv`, `Table_Residuals_Test.csv`
- `Symbolic_Equations.txt` — human-readable prediction equations
- `Fig1_Performance.png` through `Fig8_Sparsity.png` (300 DPI)

---

### Step 2 — Phase 2: Extended White-Box Models
**File:** `phase2_extended_whitebox/Perovskite_WhiteBox_Phase2.m`

**Purpose:** Adds 7 additional white-box models for a total of 10 white-box models compared side-by-side.

**Runtime:** ~5–10 minutes

**Prerequisite:** `WhiteBox_Results.mat` from Step 1

**Models added:**
| # | Model | Key characteristic |
|---|---|---|
| 4 | OLS | Baseline no-regularisation; provides p-values |
| 5 | Stepwise | AIC-guided forward-backward feature selection |
| 6 | Polynomial (degree 2) | 135-term Lasso-regularised polynomial |
| 7 | Logarithmic | ln(raw inputs) feature space |
| 8 | Exponential | Target log-transformed; y = exp(β·x) |
| 9 | Power Law | Both inputs and target log-transformed |
| 10 | Physics-6 | 6-feature minimal model from Shockley + degradation physics |

**Physics-6 feature subset (indices into the 15-feature set):**
- f₂ = ln(SA) — Rau reciprocity
- f₆ = exp(−Day/τ) — burn-in kinetics
- f₇ = SA_norm × exp(−Day/τ) — degradation-weighted quality
- f₈ = V_inj — injection voltage level
- f₁₄ = P_inj — injection power
- f₁₅ = I_inj — injection current

**Outputs saved:**
- `WhiteBox_Phase2_Results.mat` — workspace for Step 3
- `Table_Grand_Performance.csv` (80 rows: 10 models × 4 targets × 2 splits)
- `Phase2_Equations.txt` — equations for all 7 new models
- `Fig9_Grand_Heatmap.png` through `Fig16_Grand_Diagnostic.png` (300 DPI)

---

### Step 2b — Physics-6 p-values and VIF Patch (REQUIRED)
**File:** `phase2_extended_whitebox/Fix_Physics6_and_VIF.m`

**Purpose:** Patches the workspace to add:
1. **Physics-6 p-values** via OLS t-statistics (standard errors from design matrix)
2. **VIF (Variance Inflation Factor)** for all 15 features — confirms that high VIF in Ω_age exponential/polynomial transforms is expected by construction and does not bias OLS under Gauss-Markov
3. **Kernel diagnostic scores** (Φ_geo, Ω_age, Ψ_inj) for all 16 models
4. **OLS p-values** if missing from Step 2

**Runtime:** ~2 minutes

**Prerequisite:** `Phase3_Complete_Results.mat` must exist (run Step 3 first if VIF is needed after the fact; otherwise run this between Steps 2 and 3)

**Key finding from VIF analysis:**
- f₈ (V_inj) has the lowest VIF = 1.48
- High VIF in Aging kernel terms is expected due to collinearity by construction (all are monotone functions of Day); this does not invalidate OLS coefficients under Gauss-Markov assumptions

**Outputs saved:**
- Updated `Phase3_Complete_Results.mat` (appended fields)
- `SuppTable_VIF_Multicollinearity.csv`
- `Table_Physics6_Detailed.csv` — full coefficient table with p-values and t-statistics

---

### Step 3 — Phase 3: Black-Box Models
**File:** `phase3_blackbox/Perovskite_BlackBox_Phase3.m`

**Purpose:** Adds 6 black-box models, completing the 16-model comparison suite.

**Runtime:** ~10–20 minutes (SVM and hyperparameter grids are the bottleneck)

**Prerequisite:** `WhiteBox_Phase2_Results.mat` from Step 2

**Models added:**
| # | Model | Hyperparameters tuned |
|---|---|---|
| 11 | K-Nearest Neighbors (KNN) | K ∈ {1,3,5,7,9,11,15,21,31,51} via 5-fold CV |
| 12 | Random Forest (RF) | nTrees ∈ {50,100,200,500}, minLeaf ∈ {1,3,5,10,20}; OOB permutation importance |
| 13 | Gradient Boosted Trees (GBT) | nTrees, learning rate ∈ {0.01,0.05,0.1}, maxSplits ∈ {4,8,16} |
| 14 | Support Vector Machine (SVM) | RBF kernel; C ∈ {0.1,1,10,50,100}, γ grid, ε grid |
| 15 | Neural Network (NN) | Architectures: [32,16], [32,16,8], [64,32], [64,32,16]; 3 restarts each |
| 16 | Weighted Ensemble | Inverse-MSE weighting of top-5 models |

**Champion model: Random Forest**
- V_oc T±15% = 98.61%
- FF T±15% = 85.42%
- PCE CV R² = 0.779 ± 0.038 (from Step 3b)
- Willmott-d(PCE) = 0.940, KGE(PCE) = 0.856

**Outputs saved:**
- `Phase3_Complete_Results.mat` — master workspace for all subsequent steps
- `Table_Grand16_Performance.csv` (128 rows: 16 models × 4 targets × 2 splits)
- `Table_Feature_Importance.csv`, `Table_Ensemble_Composition.csv`
- `Table_BlackBox_Hyperparams.csv`, `Table_Grand16_Predictions_Test.csv`
- `Fig17_Grand16_Heatmap.png` through `Fig24_Ensemble_Pie.png` (300 DPI)

---

### Step 3b — 5-Fold CV and KGE Comprehensive Patch (REQUIRED)
**File:** `phase3_blackbox/CV_KGE_Fix_V5.m`

**Purpose:** Runs proper 5-fold cross-validation for all 16 models and computes KGE alongside R² for model selection. This is essential for the final reported CV metrics.

**Runtime:** ~15–30 minutes (trains all 16 models × 4 targets × 5 folds = 320 model fits)

**Prerequisite:** `Phase3_Complete_Results.mat` from Step 3; `data/DataFull.xlsx`

**Key features:**
- Fold-specific Z-score standardisation (no CV data leakage)
- Variance-guarded R² (returns NaN when target variance < 10⁻¹⁰, rather than −∞)
- Variance-guarded KGE (returns NaN for zero-mean targets)
- Willmott-d computed per fold
- Stepwise re-run with BIC forward selection (sparser than AIC backward)

**Reported metrics from this step:**
- Physics-6: CV R²(PCE) = 0.537 ± 0.078
- Random Forest: CV R²(PCE) = 0.779 ± 0.038

**Outputs saved:**
- `CV_Results_5Fold.mat` (standalone) and appended to `Phase3_Complete_Results.mat`
- `SuppTable_S13_CrossValidation.csv` (64 rows: 16 models × 4 targets, all metrics)
- `MainFig6_KGE_Analysis.png` — 6-panel KGE comprehensive figure
- `SuppFig_S6_Feature_Selection.png` — corrected Stepwise BIC selection heatmap
- `SuppFig_S13_DayVariance.png` — per-day variance analysis (justifies CV over LODO)

---

### Step 4 — Phase 4: Publication-Quality Figures and Tables
**File:** `phase4_publication/deepseek_matlab_Nature_Main6.m`

**Purpose:** Generates all main figures (MainFig1–6) and supplementary figures (SuppFig_S1–S12) at 300 DPI with Nature Energy formatting.

**Runtime:** ~5–10 minutes

**Prerequisite:** `Phase3_Complete_Results.mat` (must include CV_Results from Step 3b)

**Outputs (in `Enhanced_Publication_V4/`):**
- `MainFigures/`: MainFig1–MainFig6 (.fig + .png, 300 DPI)
- `SuppFigures/`: SuppFig_S1–S12 (.fig + .png, 300 DPI)
- `MainTables/`: MainTable1–3 (.csv)
- `SuppTables/`: SuppTable_S1–S12 (.csv)

**Supplementary note:** `NatureEnergy_Publication_Package_V2.m` is an earlier validated version producing 5 main figures. It is retained for cross-checking individual figure panels.

---

### Step 5 — Utilities
**File:** `utils/GraphicalAbstract_MLWorkflow_v2.m`

Generates the graphical abstract (30 × 20 cm, PNG + PDF + EPS + TIFF, 300 DPI).

**File:** `utils/Perovskite_SymbolicRegression_MATLAB.m`

True symbolic regression using genetic-algorithm-based equation structure discovery (8 candidate structures × 4 targets). This is a supplementary exploration; the primary Physics-6 model uses OLS with physics-selected features.

---

## Important Notes

### Why `readmatrix()` Instead of `readtable()`

Column I in `DataFull.xlsx` has the numeric header `15` (a normalization constant, not a column name). MATLAB's `readtable()` fails to parse this correctly, converting all headers to `Var1, Var2, ...`, breaking name-based column access. `readmatrix()` reads pure numbers and skips the header row, which is then detected and removed by checking for NaN in column 1 (Day is always 1–15, never NaN).

### Stepwise Regression Exclusion from Main Manuscript

Stepwise regression is **excluded from main manuscript reporting** due to VIF instability (historically diverged to CV R² = −193 million in early runs). It is retained in the supplementary material only for feature selection visualisation (SuppFig S6).

### 26-Feature Set Exclusion

Cross-terms introducing VIF instability and CV overfitting. The 26-feature set is covered only in the supplementary ablation study (15-feature vs 20-feature vs 26-feature comparison). The 15-feature set is the validated primary feature space for all main results.

### Tolerance Accuracy as Primary Metric

R² is unreliable as the primary metric for V_oc due to its narrow dynamic range (0.80–1.11 V). The primary reported metric is **T±%** (tolerance accuracy). See `docs/metrics_framework.md` for the full three-role metric framework.
