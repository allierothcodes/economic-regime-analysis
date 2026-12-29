# Verification record

Private implementation review, 2026-12-24.

| Check | Result |
|---|---|
| FRED primary export | Passed: all six required columns, monthly observation dates, binary USREC |
| ALFRED exports | Passed: 69 matched January/July origins, 138 series-vintage columns across 12 files |
| Full research pipeline | Passed: 581 forecasts, six sensitivity variants plus primary; five figures |
| Independent implementation | Passed: 2,324 primary probabilities cross-checked in statsmodels; max absolute difference < 5e-8 |
| Automated pytest suite | Passed: 10 tests, one third-party pytest deprecation warning |
| Notebook format | Passed: nbformat validation |
| Notebook code execution | Passed: all seven code cells executed sequentially in IPython; six regenerated output tables matched frozen tables |
| Notebook kernel execution | Passed in private GitHub Actions run 51633896735; local review environment had denied TCP and IPC socket creation |
| Figure inspection | Passed: all five visualizations rendered and inspected |
| GitHub Actions remote run | Passed: private archived run 51633896735; 10 tests, 2,324 independently verified probabilities, and complete notebook kernel execution |

`results/verification.json` contains the independent numerical check; `results/manifest.json` records dependencies, fixed sample and source file hashes. No claim of fully point-in-time data or statistically independent monthly outcomes is made.

The release tree excludes the original observations and row-level forecast and vintage tables. This record describes the earlier private historical run, not the data-free CI. The public-release tests use independent artificial data and exercise the same estimators; the historical summaries are not asserted to be regenerated from synthetic fixtures.
