# Economic Regime Analysis

**Econometric Research · Time Series Forecasting · Probability Calibration**

### Overview

Developed a reproducible econometric research project investigating whether macroeconomic and financial indicators can predict the probability of a U.S. recession six months ahead. Using historical monthly data from the Federal Reserve's FRED and ALFRED databases, the study evaluates the predictive value of the yield curve, changes in monetary policy, unemployment dynamics and industrial production.

### Approach

Designed a controlled forecasting experiment using a historical-frequency benchmark, a univariate yield-spread probit and two multivariate probit models. Each model was re-estimated through expanding-window validation across 581 forecast origins between 1976 and 2024. The framework incorporates explicit predictor publication lags, a conservative recession-label reporting delay, training-only standardization, probability calibration diagnostics and sensitivity analysis.

To investigate the effect of revised macroeconomic data, the project also compares forecasts using contemporaneous ALFRED vintages against forecasts based on the latest revised observations at 69 matched historical origins. This distinguishes the effects of temporal alignment from the additional challenges of real-world information availability.

### Results

The simpler term-spread model produced a modest 3.0% improvement over the historical-frequency benchmark in Brier score, but not in log loss. Although the multivariate macro-financial model achieved a ROC AUC of 0.710, its probability accuracy was worse than the benchmark. The yield-spread advantage also reversed when evaluation was restricted to the period beginning in 1985. Historical macroeconomic vintages changed individual estimated probabilities by as much as 5.59 percentage points.

The results illustrate why strong ranking performance does not necessarily translate into reliable probabilities and why apparent predictive improvements require careful examination across business cycles. The study explicitly recognizes that 581 monthly forecasts represent only six recession episodes, limiting the strength and generalizability of the evidence.

### Implementation

Built a modular Python research pipeline, a single reproducible notebook, independently verified forecast results, probability calibration and episode-level visualizations, automated tests, and a GitHub Actions workflow. All 2,324 forecast and benchmark probabilities were cross-checked using an independent statsmodels implementation.

**Technologies:** Python, NumPy, pandas, SciPy, statsmodels, scikit-learn, Matplotlib, Jupyter, GitHub Actions

**Methods:** Probit maximum likelihood, expanding-window validation, probability calibration, vintage-data sensitivity, time-series forecasting

Suggested visual: `results/figures/recession_probabilities.svg`; supplemental chart: `results/figures/brier_comparison.svg`.

The portfolio release contains the code, archived aggregate findings, and synthetic offline demonstration; the original raw observations and row-level forecasts are not distributed.
