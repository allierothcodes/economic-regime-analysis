# Economic Regime Analysis

**Can macroeconomic and financial indicators predict U.S. recession risk six months ahead?**

A reproducible econometric study of monthly U.S. recession-state forecasts. The experiment compares an expanding historical-frequency benchmark to three probit specifications, explicitly separates ranking performance from probability accuracy, and evaluates sensitivity to publication timing, outcome availability and data revisions.

![Six-month-ahead recession probabilities](results/figures/recession_probabilities.svg)

## Research findings

The primary pseudo-out-of-sample experiment contains **581 monthly forecasts** (January 1976–May 2024 origins; July 1976–November 2024 targets), including **58 recession months across six distinct recession episodes**.

| Model | Brier ↓ | Brier skill ↑ | Log loss ↓ | ROC AUC ↑ | Average precision ↑ |
|---|---:|---:|---:|---:|---:|
| Historical frequency | 0.0945 | 0.0% | **0.3430** | 0.438 | 0.084 |
| Term spread probit | **0.0916** | **3.0%** | 0.3626 | 0.703 | **0.287** |
| Financial probit | 0.0988 | −4.5% | 0.4179 | 0.676 | 0.273 |
| Macro + financial probit | 0.1084 | −14.7% | 0.6021 | **0.710** | 0.246 |

- The term-spread probit modestly improves Brier score over the historical benchmark, but worsens log loss. Its advantage is metric- and era-dependent: when scoring only origins from 1985 onward, Brier skill is −2.0%.
- The multivariate specifications do not improve probability accuracy. The macro-financial model ranks recession months relatively well but assigns overconfident probabilities, yielding particularly poor log loss.
- Observed test prevalence is 10.0%, versus mean forecasts of 15.8% (benchmark), 13.3% (spread), 14.1% (financial) and 14.7% (macro-financial). Historical base rates shift; discrimination is not calibration.
- ALFRED historical-vintage comparisons across 69 semiannual origins show an average absolute change of 0.89 percentage points in the macro-financial forecast and a maximum change of 5.59 points. This verifies a revision effect, not its universality.

![Brier score comparison](results/figures/brier_comparison.svg)

**Conclusion:** The yield curve contains historical predictive information, but this sample does not establish a robust, well-calibrated recession forecasting system. More predictors are not necessarily better. These findings are descriptive, not statistically significant claims or investment advice.

## Research design

### Target and information set

At the **end of calendar month** t, estimate the probability that USREC equals 1 in month t+6. This is a point-in-time recession-state forecast, not the probability of a recession occurring at any time in the next six months or of a recession beginning exactly six months later. USREC marks the first month after the NBER peak through the trough.

Predictors are monthly, deliberately lagged and never interpolated.

| Predictor | Construction at origin t | Primary lag |
|---|---|---:|
| Term spread | GS10 − TB3MS (percentage points) | 1 month |
| Policy-rate change | FEDFUNDS − FEDFUNDS twelve months earlier | 1 month |
| Unemployment change | UNRATE − UNRATE three months earlier | 2 months |
| Production growth | 100 × twelve-month log change in INDPRO | 2 months |

The spread is a long-history proxy, not the identical investment-basis 10y–3m spread: GS10 uses constant-maturity investment-basis yields; TB3MS is discount-basis. All series, sources, snapshot dates and vintage export links are documented in [data/README.md](data/README.md).

### Models

The benchmark is the mean of the historical binary targets available to each training fold, not the unconditional mean of the test period. The three probit models estimate P(y = 1 | x) = Φ(α + x′β) via maximum likelihood:

1. Univariate: term spread.
2. Financial: spread and policy-rate change.
3. Macro + financial: both financial features, unemployment change and industrial production growth.

Models are intentionally parsimonious. Features are standardized using each training fold only. The stable normal log-CDF likelihood uses an analytical gradient and checks numerical convergence. No feature selection, random shuffle, or hyperparameter tuning on the test set.

### Expanding-window validation

The first usable common feature origin is August 1955. For each forecast month t, fit all four models on the same complete-case history through t−6−24 = t−30 (inclusive), predict once, and expand month by month. The six-month gap matures the outcome; the additional 24-month label buffer approximates NBER reporting delays. For example, a January 1976 forecast trains only on origins through July 1973 (targets through January 1974).

NBER labels are retrospective. According to its [dating FAQ](https://www.nber.org/research/business-cycle-dating/business-cycle-dating-procedure-frequently-asked-questions), published peak/trough announcements have historically followed turning points by varying lengths, with some dates delayed 20–21 months. The buffer is a conservative rule, **not a reconstruction of the official announcement calendar**, especially for early sample years. Label delay sensitivity uses 12 and 36 months. The final target is November 2024, allowing 24 months to mature by the November 2026 snapshot.

### Data vintages and leakage

Market predictors use the preceding observation month. Macro predictors use a two-month lag to allow normal publication delays, rather than assuming observation dates equal release dates. The Federal Reserve's [G.17 release](https://www.federalreserve.gov/releases/G17/) documents both monthly releases and annual revisions. Lags are conservative proxies; unusual historical release delays are not exactly modeled.

Primary data are a December 24, 2026 FRED snapshot. **Lagging final-revised data does not eliminate revision leakage.** This is a pseudo-real-time study, not a verified real-time forecast backtest. Standardization, target shifts and training eligibility prevent the common direct forms of temporal leakage; they do not reconstruct every vintage.

For a concrete revision sensitivity, ALFRED snapshots as of January and July month ends from January 1990 through January 2024 replace both macro series' complete training and prediction histories. Each comparison uses matched complete-case training dates, identical financial predictors and delayed final labels. The financial series are still latest-vintage; this is a **partial historical-vintage experiment**, not a full real-time replication. See [ALFRED help](https://alfred.stlouisfed.org/help). Financial rates are generally less revised than macro series but corrections remain possible.

### Evaluation and sensitivity

Brier score measures mean squared probability error; Brier skill measures relative improvement versus the expanding benchmark. Log loss penalizes highly confident mistakes. ROC AUC and average precision measure ranking; the latter is informative when positives are rare. The benchmark's AUC can differ from 0.5 because its historical frequency changes over time. Calibration uses fixed probability bins (counts are saved), mean probability/frequency comparison and proper scores; no ex-post recalibration is fitted on test data.

![Reliability diagrams](results/figures/calibration.svg)

| Sensitivity | Term spread Brier skill | Macro + financial Brier skill |
|---|---:|---:|
| Primary | +3.0% | −14.7% |
| Macro lag 1 month | +3.0% | −15.3% |
| All predictor lags 3 months | +9.4% | −7.7% |
| Label delay 12 months | +3.1% | −14.9% |
| Label delay 36 months | +2.1% | −15.6% |
| Score 1985 onward | −2.0% | −12.5% |
| Omit Jul 2019–Dec 2021 target months from scoring | +3.7% | −9.4% |

The last two rows change only the scored subset, not what models learned. Alternative lags are robustness checks, not a search for the best configuration. The 12-month label lag may still be too short for some NBER announcements. On the semiannual revision sample (five recession targets) historical-vintage macro Brier score is 0.0916 compared with 0.0933 on the matched revised-vintage sample. This small sample cannot establish whether using revised data systematically inflates performance.

![Six-month forecast at each episode onset](results/figures/episode_onsets.svg)

![Historical versus latest-vintage probabilities](results/figures/vintage_comparison.svg)

### Independent events, not independent months

The 58 positive target months are clustered in only six episodes. Long recessions receive more weight in monthly metrics, and training/forecast windows overlap. Episode-level onset forecasts and within-episode average/max probabilities are supplied separately. No IID standard errors, significance tests, or random cross-validation are reported; a block bootstrap with so few independent business-cycle episodes would also be unstable. The benchmark and more complex models are all vulnerable to structural change, geopolitical and pandemic shocks, and rare-event uncertainty. Recession state is not the same as recession onset: some forecasts for later months of a recession are made after recession has begun. This limits interpretation as an early-warning tool; onset rows isolate forecasts made exactly six months before each first recession month.

## Reproduce

The historical research was verified against a frozen private snapshot on Python 3.12. The public-release tree intentionally omits raw FRED/ALFRED observations and row-level forecast/vintage tables. The published figures, aggregated tables, checksums and historical verification report remain as research evidence, not as newly reproduced results. The original sources are credited below.

### Run the offline synthetic demonstration

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
python research.py --demo --output outputs/demo
python verify.py --data-dir outputs/demo/demo_inputs --results outputs/demo
```

The demo produces entirely artificial, seed-controlled monthly data and vintages. It exercises the same feature transformations, expanding-window predictors, probability scores, sensitivity analysis, independent statsmodels check and figures. It does **not** recreate the historical research numbers. Use a new output directory for each demo. Generated local inputs and results are ignored by Git. No API keys or data downloads are required.

Open [the notebook](notebooks/economic_regime.ipynb) in Jupyter: it runs the synthetic demo and separately displays archived historical figures and summaries.

### Reproduce the original experiment with independently obtained inputs

Only use data you have permission to obtain and use. See [data provenance and input schema](data/README.md). Place permitted, compatible exports in a separate local directory and run:

```bash
python research.py --data-dir /path/to/local/inputs --output outputs/historical
python verify.py --data-dir /path/to/local/inputs --results outputs/historical
```

Add `--check-published` to the verification command only if the 13 input checksums match the original snapshot. That mode checks the archived aggregate tables and vintage summary as well as the independent probabilities. Different vintages may produce different results. `--skip-vintages` on research.py runs primary and sensitivity analyses only. Do not use it with `--check-published`.

### Repository layout

```text
economic_regime.py      Features, probit, evaluation, vintage logic
research.py             Research and demo pipeline + figures
verify.py               Independent statsmodels cross-check
demo_data.py            Deterministic artificial input generator
data/                   Source citations and local input schema (no observations)
notebooks/              Synthetic demo and archived historical findings
results/                Historical aggregate summaries, figures, provenance hashes
tests/                  Offline synthetic validation and historical summary checks
.github/workflows/      Data-free automated tests and notebook execution
CASE_STUDY.md           Portfolio case study
```

### Verification

The original private run verified all 581 historical forecast origins and 2,324 probabilities; maximum absolute difference was less than 0.00000005. See [verification.json](results/verification.json) and [VERIFICATION.md](VERIFICATION.md). The public-release CI uses artificial inputs instead, including independent estimation, temporal leakage checks and notebook execution. No claim is made that synthetic results are historical evidence.

### References

- Estrella, A., & Mishkin, F. S. (1998). Predicting U.S. recessions: Financial variables as leading indicators. *Review of Economics and Statistics*, 80(1), 45–61. [NBER working paper](https://www.nber.org/papers/w5379).
- Federal Reserve Bank of St. Louis, [FRED](https://fred.stlouisfed.org/) and [ALFRED](https://alfred.stlouisfed.org/), retrieved December 24, 2026.
- NBER, [Business Cycle Dating](https://www.nber.org/research/business-cycle-dating) and [Dating FAQ](https://www.nber.org/research/business-cycle-dating/business-cycle-dating-procedure-frequently-asked-questions).
- Individual originating data agencies: Federal Reserve Board and Bureau of Labor Statistics; see [data citations](data/README.md).

Independent portfolio research. Not affiliated with the Federal Reserve or NBER. No investment advice. Raw FRED/ALFRED data are not distributed with the release. Historical findings are presented as independent noncommercial research with source attribution.

## Copyright & usage

Copyright © 2026 Allie Roth. All rights reserved in original material to the extent those rights are held.

This repository is prepared for professional portfolio and technical evaluation purposes. No open-source license is granted. Except as permitted by applicable law, GitHub's Terms of Service, or applicable third-party licenses, reproduction, redistribution, modification and commercial use of the original material require prior written permission.

Third-party software and data remain subject to their respective licenses and terms. The copyright notice does not claim exclusive rights in FRED/ALFRED observations, NBER recession dates, or AI-generated material. See [data provenance](data/README.md) for source attribution and local-input requirements.
