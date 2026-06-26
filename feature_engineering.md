# Feature Engineering — Physics Derivation

This document describes the derivation and physical justification for each of the 15 physics-informed features used in this work, organised by kernel.

---

## Normalization Constants

All features are dimensionless. The following constants are used:

| Symbol | Value | Source |
|---|---|---|
| SA_max | 1081.01 a.u. | Maximum observed spectral area across all 484 measurements |
| Day_max | 15 days | Maximum degradation day in the experiment |
| V_max | 6.2 V | Maximum injection voltage applied |
| I_max | 150 mA | Maximum injection current applied |
| τ | 5 days | Degradation time constant — **experimentally determined from exponential decay fitting** |
| V_ref | 1.04 V | Reference voltage ≈ 40 k_B T / q at 300 K |

---

## Kernel 1 — Geometry (Φ_geo): Device Optical Quality

These three features capture the instantaneous optical quality of the device, independent of time or injection conditions. They are inspired by the Rau reciprocity theorem, which connects electroluminescence emission to photovoltaic performance.

### f₁ — SA_Norm = SA / SA_max

**Formula:** `SA_Norm = SA / 1081.01`

**Physics:** Normalised EL intensity. Higher SA indicates stronger radiative recombination, hence better charge carrier selectivity and lower non-radiative recombination losses. Under Rau reciprocity:

```
V_oc = (k_B T / q) · ln(EQE_EL · J_sc / J_0)
```

where EQE_EL (external quantum efficiency of electroluminescence) correlates with SA. This is the direct photovoltaic–EL reciprocity link.

---

### f₂ — ln_SA = ln(SA)

**Formula:** `ln_SA = ln(SA)`

**Physics:** From the Shockley detailed balance and Rau reciprocity, **V_oc scales linearly with ln(EL intensity)**:

```
ΔV_oc = (k_B T / q) · Δln(EQE_EL)
```

This makes ln(SA) the most physically direct feature for V_oc prediction. It is the single most important white-box predictor for V_oc.

---

### f₃ — SA_sq = (SA / SA_max)²

**Formula:** `SA_sq = (SA / SA_max)²`

**Physics:** Quadratic defect-density scaling. In trap-assisted (Shockley-Read-Hall) recombination, the non-radiative recombination rate scales as n_trap × n_carrier. When carrier density is low (open-circuit, device-limited), the EL intensity scales approximately as the square of the minority carrier quasi-Fermi level splitting. This quadratic term captures second-order effects in devices with moderate trap densities.

---

## Kernel 2 — Aging (Ω_age): Degradation Kinetics

These five features capture the temporal evolution of device performance during ambient degradation. The dominant predictor in this kernel — and across all 16 model families — is the exponential decay term.

### f₄ — Day_lin = Day / Day_max

**Formula:** `Day_lin = Day / 15`

**Physics:** Linear degradation timeline. Some degradation mechanisms (e.g. slow ion migration, gradual interface oxidation) scale approximately linearly with time. This term captures the baseline linear component of performance decline.

---

### f₅ — Day_sq = (Day / Day_max)²

**Formula:** `Day_sq = (Day / 15)²`

**Physics:** Accelerated degradation. Autocatalytic degradation mechanisms (e.g. moisture-induced decomposition where water ingress accelerates further degradation) produce super-linear time dependence. The quadratic term captures the increasing rate of degradation as the device ages.

---

### f₆ — exp_decay = exp(−Day / τ), τ = 5 days ⭐ DOMINANT PREDICTOR

**Formula:** `exp_decay = exp(−Day / 5)`

**Physics:** This is the **key finding** of the work. It describes burn-in degradation kinetics — the rapid initial performance loss common in fresh perovskite devices — following a first-order rate law:

```
P(t) = P₀ · exp(−t / τ) + P_stable
```

The time constant **τ = 5 days** was not assumed but emerged consistently from all 16 model families when the exponential decay family was included in the feature set. It represents the characteristic timescale of ion redistribution, moisture-induced trap formation, or interfacial degradation in ambient-condition MAPbI₃ devices.

This feature is ranked **#1 in feature importance** by both Random Forest and Gradient Boosted Trees for J_sc, FF, and PCE.

---

### f₇ — SA_norm_exp = SA_Norm × exp(−Day / τ)

**Formula:** `SA_norm_exp = (SA / SA_max) · exp(−Day / 5)`

**Physics:** Cross-kernel interaction between optical quality and aging. This captures the physical reality that the correlation between EL intensity and IV performance changes over time: a fresh device with high SA has reliably high PCE, but after burn-in the SA–PCE relationship weakens. This term encodes the degradation-weighted optical quality — essentially, "how much of the EL signal can still be trusted as a performance predictor given the device age."

---

### f₁₀ — Day_over_SA = Day / SA

**Formula:** `Day_over_SA = Day / SA`

**Physics:** Degradation-to-quality ratio. High Day/SA indicates an aged device with weak EL emission — the most degraded state. This ratio is a direct proxy for the severity of non-radiative recombination losses relative to the current device age, and provides a complementary signal to the exponential decay term.

---

## Kernel 3 — Injection (Ψ_inj): Electrical Excitation Conditions

These seven features capture how the device responds to different injection conditions during the EL measurement. They are necessary because multiple (V, I) injection points are used per device per day to populate the feature space.

### f₈ — V_inj = V / V_max

**Formula:** `V_inj = V / 6.2`

**Physics:** Normalised injection voltage. At forward bias, the device operates as a light-emitting diode. The injection level controls which recombination pathways dominate. This feature carries information about the operating regime of the device during measurement.

---

### f₉ — exp_V_over_Vt = exp(V / V_ref) / normaliser

**Formula:** `exp_V_over_Vt = exp(V / 1.04) / max_train`

**Physics:** Shockley diode exponential. In the ideal diode model, current scales as exp(V / n·V_T), where V_T = k_B T / q ≈ 26 mV at 300 K and n is the ideality factor. Using V_ref = 1.04 V ≈ 40 V_T corresponds to an effective ideality factor of ~40, consistent with the multi-diode recombination kinetics observed at high injection in perovskites. This term directly mirrors the diode equation.

---

### f₁₁ — inv_V = (1 / V) / normaliser

**Formula:** `inv_V = (1 / max(V, 0.01)) / max_train`

**Physics:** Inverse voltage dependence. At low injection voltages, space-charge-limited conduction and recombination in the bulk produces a 1/V dependence of certain loss terms. This feature is relevant for measurements taken at low forward bias.

---

### f₁₂ — I_sq = (I / I_max)²

**Formula:** `I_sq = (I / 150)²`

**Physics:** Quadratic current losses. Joule heating (P = I²R) and bimolecular recombination (rate ∝ n²) both scale as I². At high injection currents, these second-order losses become significant and affect the correlation between EL intensity and device performance.

---

### f₁₃ — SA_over_V = (SA / SA_max) / (V / V_max)

**Formula:** `SA_over_V = SA_Norm / V_inj`

**Physics:** Spectral–voltage coupling. This ratio captures the efficiency of converting electrical injection (V) into optical emission (SA). A device with high SA/V is an efficient light emitter at modest bias — indicating low non-radiative recombination losses and good charge transport.

---

### f₁₄ — P_inj = (V × I) / (V_max × I_max)

**Formula:** `P_inj = (V · I) / (6.2 × 150)`

**Physics:** Normalised injection power. The total electrical power injected during EL measurement determines the photon flux and the operating point on the diode curve. This single-parameter summary of the injection condition is particularly useful for predicting J_sc, which is sensitive to the carrier generation rate.

---

### f₁₅ — I_inj = I / I_max

**Formula:** `I_inj = I / 150`

**Physics:** Normalised injection current. Complements V_inj by independently encoding the current injection level. The (V_inj, I_inj, P_inj) triplet provides a redundant but mutually informative description of the injection operating point in the (V, I) space.

---

## Feature Selection Summary

The Physics-6 model selects the single most physically justified feature from each physical phenomenon:

| Physics-6 Feature | Physical phenomenon captured |
|---|---|
| f₂ ln(SA) | Rau reciprocity — direct V_oc predictor |
| f₆ exp(−Day/τ) | Burn-in degradation kinetics |
| f₇ SA·exp(−Day/τ) | Degradation-weighted optical quality |
| f₈ V_inj | Injection operating point (voltage) |
| f₁₄ P_inj | Injection operating point (power) |
| f₁₅ I_inj | Injection operating point (current) |

This 6-feature subset achieves:
- V_oc tolerance accuracy T±15% = 94.44%
- FF tolerance accuracy T±20% = 90.28%
- PCE cross-validation R² = 0.537 ± 0.078

while providing **fully interpretable equations** traceable to established semiconductor physics.
