# Data provenance

All observations in the private research snapshot were retrieved 2026-12-24 from Federal Reserve Economic Data (FRED) and Archival Federal Reserve Economic Data (ALFRED), Federal Reserve Bank of St. Louis. The frozen CSVs are not distributed with the release; checksums are in `results/manifest.json`. The public demo is artificial and needs no key, subscription, or network.

- [GS10](https://fred.stlouisfed.org/series/GS10) — Board of Governors, 10-year Treasury constant maturity yield, monthly percent.
- [TB3MS](https://fred.stlouisfed.org/series/TB3MS) — Board of Governors, 3-month Treasury bill secondary market rate (discount basis), monthly percent.
- [FEDFUNDS](https://fred.stlouisfed.org/series/FEDFUNDS) — Board of Governors, effective federal funds rate, monthly percent.
- [UNRATE](https://fred.stlouisfed.org/series/UNRATE) — Bureau of Labor Statistics, civilian unemployment rate, seasonally adjusted, monthly percent.
- [INDPRO](https://fred.stlouisfed.org/series/INDPRO) — Board of Governors, industrial production total index, seasonally adjusted, monthly.
- [USREC](https://fred.stlouisfed.org/series/USREC) — Federal Reserve Bank of St. Louis, NBER-based recession indicator, month following peak through trough, monthly 0/1.

Primary export: https://fred.stlouisfed.org/graph/fredgraph.csv?id=USREC,GS10,TB3MS,FEDFUNDS,UNRATE,INDPRO

ALFRED exports: `alfred_sources.csv` records every request URL and saved file. Each date column represents the values archived as of the last calendar day of a January or July origin. Requests were batched in groups of six origins (12 series-vintage columns). Historical series are not spliced across vintages. The primary data are latest revised values, not 581 reconstructed historical vintages.

The underlying series are not relicensed by this project. Review the [FRED/ALFRED terms](https://fred.stlouisfed.org/legal/terms/) and originating agencies' conditions before acquiring or using data. The original research files are preserved separately, not in the release Git history. The source links and historical vintage request list document provenance and are not an automated downloader. Do not assume a fresh download matches the original snapshot.

## Local input schema

Provide permitted data in an external local directory; do not commit it. The code expects:
- `fred_2026-12-24.csv`: monthly `observation_date` (YYYY-MM-DD), GS10, TB3MS, FEDFUNDS, UNRATE, INDPRO and binary USREC. A different permitted snapshot may use this schema-compatible filename; the manifest hashes, not the filename, establish identity.
- `alfred_*.csv`: monthly `observation_date`, paired `UNRATE_YYYY-MM-DD` and `INDPRO_YYYY-MM-DD` columns for January and July month-end vintages from January 1990 through January 2024 (69 origins). Missing observations remain missing. For a primary-only run, use `--skip-vintages`.

The originating source agencies include the [Federal Reserve Board](https://www.federalreserve.gov/), [Bureau of Labor Statistics](https://www.bls.gov/), and [NBER business cycle dating](https://www.nber.org/research/business-cycle-dating). Alternative data/vintage sources may have different coverage and must be validated.

Run `python research.py --demo --output outputs/demo` to generate an explicitly synthetic input fixture and exercise the pipeline without historical data. Generated data and research outputs stay local.
