# 🏥 Survival Analysis & Censored Data — Brain Cancer & Clinical Trial Modeling

> **Skills Demonstrated:** Survival Analysis · Kaplan-Meier Estimator · Cox Proportional Hazards Model · Bootstrap Resampling · Log-Rank Test · Censored Data Handling · Hazard Ratios · Greenwood Formula · Python · Lifelines · Scikit-learn

---

## 🎯 Project Overview

This project applies **Survival Analysis** techniques to real-world clinical and medical data — answering questions that traditional regression cannot: *"Not just whether an event occurs, but WHEN?"*

Two exercises are covered:

1. **BrainCancer Dataset** — Kaplan-Meier survival curves, Bootstrap SE estimation, Cox PH model with all predictors, and stratified KM curves by Karnofsky Index
2. **Table 11.4 Clinical Trial Data** — Group comparison via KM curves, Cox PH model with group covariate, and Log-Rank test vs Cox score statistic equivalence

> **Why Survival Analysis Matters:** Standard classification ignores *time-to-event* information and cannot handle censored observations (patients still alive at study end). Survival models extract maximum insight from incomplete follow-up data — critical in healthcare, insurance, and customer churn modeling.

---

## 📁 Datasets Used

| Dataset | Source | Size | Target Variable |
|---------|--------|------|----------------|
| **BrainCancer** | Real clinical study (ISLP) | 88 patients, 8 features | Survival time + status (censored/event) |
| **Table 11.4** | ISLP textbook clinical example | 6 observations, 3 features | Time-to-event by group (X < 2 vs X ≥ 2) |

**BrainCancer Features:**

| Feature | Description |
|---------|-------------|
| `sex` | Male / Female |
| `diagnosis` | HG glioma / LG glioma / Meningioma / Other |
| `loc` | Tumor location (Infra/Supratentorial) |
| `ki` | Karnofsky Index (40–100, functional ability score) |
| `gtv` | Gross tumor volume (cm³) |
| `stereo` | Stereotactic method (SRS / SRT) |
| `status` | 1 = event (death), 0 = censored (alive at study end) |
| `time` | Follow-up time in months |

---

## 🔧 Techniques & Tools Applied

| Technique | Library | Purpose |
|-----------|---------|---------|
| Kaplan-Meier Estimator | `lifelines.KaplanMeierFitter` | Non-parametric survival curve estimation |
| ±1 SE Bands | `lifelines` alpha parameter | Uncertainty quantification around KM curve |
| Bootstrap (B=200, n=88) | `numpy.random.default_rng` | Empirical SE estimation without formula assumptions |
| Greenwood Formula | Manual implementation | Analytical SE for bootstrapped survival function |
| Cox Proportional Hazards Model | `lifelines.CoxPHFitter` | Semi-parametric regression with censored data |
| Hazard Ratio Interpretation | `exp(coef)` | Effect size on instantaneous risk |
| Stratified KM Curves | `groupby` + `KaplanMeierFitter` | Survival curves adjusted per subgroup |
| Log-Rank Test | `lifelines.statistics.logrank_test` | Non-parametric group comparison |
| Score Statistic Equivalence | Cox model p-value vs log-rank p-value | Theoretical verification |

**Libraries:** `numpy` · `pandas` · `lifelines` · `matplotlib` · `scipy` · `ISLP`

---

## 📊 Key Results

### Exercise 10 — Brain Cancer Survival Analysis (n=88 patients)

#### (a) Kaplan-Meier Survival Curve

| Timepoint | KM Survival Estimate |
|-----------|---------------------|
| t = 0 months | 1.000 (100%) |
| t = 0.07 months | 0.9886 |
| t = 1.41 months | 0.9771 |
| t = 65.02 months | 0.4515 |
| t = 82.56 months | **0.4515** (final estimate) |

> **Interpretation:** Approximately **45% of brain cancer patients** survived beyond the study follow-up period. The KM curve drops steeply in the first 30 months, then plateaus — indicating most events occur early post-diagnosis.

---

#### (b) Bootstrap SE Estimation (B=200 samples, n=88)

**Bootstrap SE values at selected timepoints (Greenwood Formula applied):**

| Timeline (months) | Bootstrap SE |
|-------------------|-------------|
| 0.00 | 0.0114 |
| 0.07 | 0.0227 |
| 1.41 | 0.0437 |
| 4.16 | 0.0651 |
| 7.25 | 0.1442 |
| 11.57 | ~0.200 |

> **Finding:** Bootstrap SE increases over time as fewer patients remain at risk — consistent with widening confidence bands in the KM plot. Bootstrap-estimated SEs closely match the analytical SEs from `lifelines`, validating both approaches.

---

#### (c) Cox Proportional Hazards Model — All Predictors

**Model fitted on n=87 (1 missing value dropped)**

| Predictor | Coefficient | SE | p-value | Significant? |
|-----------|-------------|-----|---------|--------------|
| sex[Male] | 0.1837 | 0.360 | 0.610 | ❌ |
| **diagnosis[LG glioma]** | **-1.2395** | **0.580** | **0.032** | ✅ |
| **diagnosis[Meningioma]** | **-2.1546** | **0.451** | **0.000002** | ✅ |
| **diagnosis[Other]** | **-1.2689** | **0.618** | **0.040** | ✅ |
| loc[Supratentorial] | 0.4412 | 0.704 | 0.531 | ❌ |
| **ki** | **-0.0550** | **0.018** | **0.003** | ✅ |
| gtv | 0.0343 | 0.022 | 0.125 | ❌ |
| stereo[SRT] | 0.1778 | 0.602 | 0.768 | ❌ |

**Hazard Ratio Interpretation for significant predictors:**

| Predictor | Hazard Ratio (e^coef) | Meaning |
|-----------|----------------------|---------|
| diagnosis[Meningioma] | **e^(−2.155) = 0.116** | Meningioma patients have **88% lower hazard** vs HG glioma |
| diagnosis[LG glioma] | e^(−1.240) = 0.289 | LG glioma has **71% lower hazard** vs HG glioma |
| diagnosis[Other] | e^(−1.269) = 0.281 | Other diagnosis has **72% lower hazard** vs HG glioma |
| ki (per 1-unit increase) | e^(−0.055) = 0.946 | Each 1-point increase in Karnofsky Index reduces hazard by **5.4%** |

> **Key Clinical Finding:** Diagnosis type is the strongest predictor. Meningioma has the best prognosis (88% lower death hazard vs HG glioma). Higher Karnofsky Index (better functional status) is significantly protective — each 10-point improvement reduces hazard by ~43%.

---

#### (d) Stratified KM Curves by Karnofsky Index (ki)

**Groups (ki=40 merged into ki=60 due to n=1):**

| ki Group | Patients | Interpretation |
|----------|---------|----------------|
| ki = 60 | Small group (merged 40+60) | Low functional ability — poorest prognosis |
| ki = 70 | Moderate group | Moderate functional limitation |
| ki = 80 | Moderate group | Some functional limitation |
| ki = 90 | Largest group | Minor symptoms, near-normal function |
| ki = 100 | Healthy group | Normal function — best prognosis |

> **Finding:** Higher Karnofsky Index groups show consistently better survival — the KM curves are clearly separated, confirming ki as a strong prognostic factor, consistent with the Cox model result (p=0.003).

---

### Exercise 11 — Group Comparison Using Table 11.4 (n=6)

**Groups defined:** Group 1 (X < 2, n=4) vs Group 2 (X ≥ 2, n=2)

#### (a) Kaplan-Meier Group Comparison

| Group | Observations | Event times | Visual Difference? |
|-------|-------------|-------------|-------------------|
| Group 1 (X < 2) | n=4 | Y = 26.5, 57.3, 20.2, 89.8 | Overlapping CIs |
| Group 2 (X ≥ 2) | n=2 | Y = 37.2, 90.8 | Overlapping CIs |

> **Visual finding:** The confidence intervals of both groups overlap substantially — suggesting no significant survival difference between the two groups by eye.

---

#### (b) Cox Proportional Hazards Model — Group Covariate

| Predictor | Coefficient | SE | p-value |
|-----------|-------------|-----|---------|
| group | **-0.3401** | 1.236 | **0.783** |

**Hazard Ratio:** e^(−0.340) = **0.711**

> **Interpretation:** Group 2 (X ≥ 2) has approximately **29% lower hazard** than Group 1 (X < 2). However, the p-value of **0.783** provides **no statistical evidence** that the true coefficient is non-zero — the sample is too small to detect a difference.

---

#### (c) Log-Rank Test vs Cox Score Statistic — Equivalence Verified ✅

| Method | Test Statistic | p-value | -log₂(p) |
|--------|---------------|---------|-----------|
| **Log-Rank Test** | **0.08** | **0.78** | 0.35 |
| **Cox Model Score Statistic** | — | **0.783** | — |

> **Theoretical Verification Confirmed:** The log-rank test p-value (**0.78**) is identical to the Cox model score statistic p-value (**0.783**) — exactly as predicted by the theory in Section 11.5.2. This equivalence holds precisely when the covariate is binary, demonstrating that the log-rank test is a special case of the Cox score test.

---

## 💡 Business Insights

1. **Diagnosis Type Dominates Survival:** Meningioma patients have 88% lower death hazard than HG glioma patients. Clinical trial stratification by diagnosis type is essential — pooling them without adjustment severely distorts survival estimates.

2. **Karnofsky Index is a Reliable Biomarker:** Each 10-point improvement in ki reduces hazard by ~43% (p=0.003). This validates ki as a routine screening tool for treatment intensity decisions in oncology.

3. **Bootstrap Validates Analytical Formulas:** Bootstrap SE (B=200) closely matches Greenwood formula SEs — confirming that lifelines' analytical uncertainty estimates are reliable even with small clinical samples (n=88).

4. **Log-Rank = Cox Score for Binary Covariates:** The mathematical equivalence (both p=0.78) is verified empirically. In practice, this means analysts can use either test interchangeably for two-group comparisons, but Cox extends naturally to multiple covariates and continuous predictors.

5. **Applications Beyond Healthcare:** Survival analysis techniques apply directly to customer churn (time-to-cancellation), equipment failure (time-to-breakdown), and employee attrition (time-to-resignation) — any domain where *when* an event occurs matters as much as *whether* it occurs.

---

## 🗂️ File Structure

```
Chapter_11_Applied_Exercise_Solutions/
│
├── Chapter_11.ipynb          ← Main analysis notebook (all exercises)
├── Chapter_11.html           ← Rendered HTML version (easy browser viewing)
├── Chapter_11.qmd            ← Quarto source file
├── table11_4.csv             ← Manual data table from textbook
└── README.md                 ← This file
```

---

## ▶️ How to Run

```bash
# Install dependencies
pip install ISLP lifelines pandas numpy matplotlib scipy

# Launch notebook
jupyter notebook Chapter_11.ipynb
```

---

## 📚 Reference

James, G., Witten, D., Hastie, T., Tibshirani, R., & Taylor, J. (2023).
*An Introduction to Statistical Learning with Applications in Python.* Springer.
Chapter 11: Survival Analysis and Censored Data — Applied Exercises 10–11.

---

## 🙏 Acknowledgements

Special thanks to **Karim Aboussel Ham** whose repository [ISLP-applied-solutions](https://github.com/KarimABOUSSELHAM) provided useful guidance and reference during the completion of this project.

---

## 👤 About the Author

**Shad Ali Shah**
🎓 MPhil Economics Student — School of Economics, Quaid-i-Azam University, Islamabad
💡 Passionate about the intersection of **Economics**, **Data Science**, and **Machine Learning**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/shadalishah)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/shadalishah)

---

*Part of the [ML Portfolio](../README.md) by Shad Ali Shah*
