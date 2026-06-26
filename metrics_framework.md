# Metrics Framework — Three-Role Principle

## Why R² Alone Is Insufficient for This Work

R² (coefficient of determination) is the most widely reported regression metric, but it has a critical limitation: **it is unbounded below zero and scales with the variance of the target variable**. For V_oc, which spans only 0.80–1.11 V (a 0.31 V range) across 484 measurements, a model that predicts 0.95 V for every sample achieves R² ≈ 0.00 even though the absolute error is only ~0.1 V — well within measurement uncertainty. Conversely, a model with R² = 0.40 for V_oc may still meet the ±2% tolerance required for comparative device screening.

This is why the manuscript adopts a **three-role metric framework**, where each metric class serves a distinct scientific purpose.

---

## Three-Role Metric Framework

### Role 1 — Training R²: Equation Validation Only

**When used:** Reported alongside coefficient tables for white-box models (Physics-6, OLS, Ridge, etc.)

**Purpose:** Confirms that the fitted equation captures the training data structure. A very low training R² (e.g. < 0.20) would indicate that the chosen feature set or equation form is fundamentally mismatched to the target.

**What it does NOT indicate:** Generalisation ability. A model can have Training R² = 0.99 and Test R² = −5.0 (severe overfitting).

**Rule:** Training R² is reported in coefficient tables but is **never used to rank or select models**.

---

### Role 2 — Test Tolerance Accuracy T±p%: Prediction Performance

**Definition:**

```
T±p%(model, target) = (number of test predictions within ±p% of measured value) / N_test × 100%
```

**Why tolerance accuracy?** For practical device screening, the relevant question is: "What fraction of my predictions are accurate enough to make a correct pass/fail decision?" A tolerance of ±15% for V_oc corresponds to distinguishing cells with V_oc > 0.9 V from those with V_oc < 0.77 V — a practically meaningful threshold for module sorting.

**Tolerance levels reported:**
- ±5%: Tight tolerance (laboratory-grade characterisation)
- ±10%: Moderate (research screening)
- ±15%: Primary reported level for V_oc and J_sc
- ±20%: Primary reported level for FF (wider range acceptable due to FF physics)
- ±25%: Manufacturing screening (broad tolerance)

**Champion model results:**

| Target | Model | T±15% | T±20% |
|---|---|---|---|
| V_oc | Random Forest | **98.61%** | — |
| V_oc | Physics-6 OLS | **94.44%** | — |
| FF | Random Forest | 85.42% | — |
| FF | Physics-6 OLS | — | **90.28%** |

**Why not R² as the primary metric for V_oc?**

The dynamic range of V_oc is only 0.31 V over 484 samples. The standard deviation of V_oc ≈ 0.08 V. When a model achieves RMSE = 0.025 V — which is excellent predictive accuracy — R² = 1 − (RMSE² / Var) = 1 − (0.000625 / 0.0064) ≈ 0.90 only if the model captures all variance, but a narrow-range target with heteroscedastic measurements frequently produces R² < 0.50 even for good predictors. Reporting T±15% = 94.44% conveys the practical utility far more directly.

---

### Role 3 — CV R² Mean ± Std: Model Selection and Stability

**Definition:** 5-fold cross-validation R², reported as mean ± standard deviation across the five folds.

**Purpose:** Used exclusively for **comparing and selecting between models**. A model with CV R² = 0.78 ± 0.04 is preferred over one with CV R² = 0.76 ± 0.18 because the lower standard deviation indicates more stable generalisation across different data partitions.

**Key constraint:** Fold-specific Z-score standardisation is applied inside each CV fold to prevent leakage (the test fold's mean and std are never seen during standardisation of the training fold).

**Results for champion models:**

| Target | Physics-6 CV R² | Random Forest CV R² |
|---|---|---|
| PCE | 0.537 ± 0.078 | **0.779 ± 0.038** |

The lower CV R² standard deviation of Random Forest (0.038 vs 0.078) confirms it is more stable in addition to being more accurate.

---

## Additional Metrics Reported

### Willmott-d (Index of Agreement)

```
d = 1 − Σ(y_pred − y_obs)² / Σ(|y_pred − ȳ| + |y_obs − ȳ|)²
```

Range: [0, 1]. Bounded above by 1 (perfect agreement) and below by 0 (no agreement). Unlike R², d is bounded and penalises large deviations relative to the mean spread rather than the variance. It is particularly useful when R² is unreliable due to narrow dynamic range.

**Champion model Willmott-d (PCE):** Random Forest d = 0.940.

### KGE (Kling–Gupta Efficiency)

```
KGE = 1 − √[(r − 1)² + (σ_pred/σ_obs − 1)² + (μ_pred/μ_obs − 1)²]
```

where r is the Pearson correlation, σ the standard deviation ratio, and μ the mean ratio. Range: (−∞, 1]. KGE decomposes performance into three independent components: correlation (r), variability ratio (σ), and bias ratio (μ). A model can have high R² but poor KGE if it systematically underestimates variability (a common failure mode in ensemble models).

**Champion model KGE (PCE):** Random Forest KGE = 0.856.

### RMSE, MAE, MAPE

Standard error metrics reported in supplementary tables for completeness:
- RMSE: Root mean squared error (same units as target)
- MAE: Mean absolute error
- MAPE: Mean absolute percentage error (%)

---

## Metric Definitions Table

| Metric | Formula | Range | Better when | Used for |
|---|---|---|---|---|
| R² | 1 − SS_res/SS_tot | (−∞, 1] | → 1 | Equation validation (training) |
| T±p% | % within ±p% | [0%, 100%] | → 100% | Prediction performance (test) |
| CV R² mean±std | mean ± std over 5 folds | (−∞, 1] | → 1, low std | Model selection |
| Willmott-d | 1 − SS_res/SS_denom | [0, 1] | → 1 | Supplementary reporting |
| KGE | 1 − √(...) | (−∞, 1] | → 1 | Supplementary reporting |
| RMSE | √(Σe²/n) | [0, ∞) | → 0 | Supplementary tables |
| MAE | Σ\|e\|/n | [0, ∞) | → 0 | Supplementary tables |
| MAPE | 100·Σ\|e/y\|/n | [0%, ∞) | → 0% | Supplementary tables |

---

## Variance Guard for R² and KGE

When a target variable has near-zero variance (e.g. all J_sc values on a given day are identical due to measurement batch effects), both R² and KGE become mathematically undefined (0/0). The MATLAB code implements variance guards:

```matlab
function r2 = safe_R2(y, yp)
    ss_tot = sum((y - mean(y)).^2);
    if ss_tot < 1e-10
        r2 = NaN;  % Target has no variance — R² undefined
    else
        r2 = 1 - sum((y - yp).^2) / ss_tot;
    end
end
```

NaN values propagate correctly through all averaging operations and are excluded from mean ± std calculations. This prevents the astronomical negative R² values (e.g. −193 million) observed in early Stepwise runs from contaminating aggregate statistics.
