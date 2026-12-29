"""A transparent monthly six-month-ahead recession forecasting experiment."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, log_ndtr
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "data/raw/fred_2026-12-24.csv"
START = "1976-01"
END = "2024-05"
MODELS = {
    "frequency": [],
    "term_probit": ["term_spread"],
    "financial_probit": ["term_spread", "policy_change"],
    "macro_financial_probit": ["term_spread", "policy_change", "unemployment_change", "production_growth"],
}
FEATURES = MODELS["macro_financial_probit"]

@dataclass(frozen=True)
class Config:
    horizon: int = 6
    market_lag: int = 1
    macro_lag: int = 2
    label_delay: int = 24
    start: str = START
    end: str = END

    def __post_init__(self):
        if self.horizon < 1 or min(self.market_lag, self.macro_lag) < 1 or self.label_delay < 0:
            raise ValueError("Use positive horizon and input lags, and nonnegative label delay.")

def load_fred(path=SNAPSHOT):
    """Read the frozen FRED snapshot without interpolating missing periods."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing local input: {path}. Run research.py --demo or see data/README.md.")
    raw = pd.read_csv(path, parse_dates=["observation_date"]).set_index("observation_date")
    raw.index = raw.index.to_period("M")
    if raw.index.has_duplicates or not raw.index.is_monotonic_increasing:
        raise ValueError("Expected sorted unique monthly data.")
    required = ["GS10", "TB3MS", "FEDFUNDS", "UNRATE", "INDPRO", "USREC"]
    raw = raw[required].apply(pd.to_numeric, errors="raise")
    if not raw.USREC.dropna().isin([0, 1]).all():
        raise ValueError("USREC must be binary.")
    return raw.reindex(pd.period_range(raw.index.min(), raw.index.max(), freq="M"))

def features(raw, config=Config()):
    """Features at the forecast origin; y is state exactly h months later."""
    m, l, h = config.market_lag, config.macro_lag, config.horizon
    frame = pd.DataFrame(index=raw.index)
    frame["term_spread"] = (raw.GS10 - raw.TB3MS).shift(m)
    frame["policy_change"] = raw.FEDFUNDS.diff(12).shift(m)
    frame["unemployment_change"] = raw.UNRATE.diff(3).shift(l)
    frame["production_growth"] = (100 * np.log(raw.INDPRO).diff(12)).shift(l)
    frame["y"] = raw.USREC.shift(-h)
    return frame.dropna(subset=FEATURES + ["y"])

def fit_probit(x, y, x_new):
    """Maximum-likelihood probit; all standardization is estimated on training rows."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float).reshape(1, -1)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    if np.any(scale <= 0) or np.unique(y).size != 2:
        raise ValueError("Nonconstant predictors and two outcome classes required.")
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    new = np.column_stack([np.ones(len(x_new)), (x_new - mean) / scale])
    # Stable log-CDF likelihood, analytical gradient. Strict convergence check.
    sign = 2 * y - 1
    def objective(beta):
        z = sign * (design @ beta)
        logcdf = log_ndtr(z)
        ratio = np.exp(-0.5*z*z - 0.5*np.log(2*np.pi) - logcdf)
        return -logcdf.mean(), -(design.T @ (sign * ratio)) / len(y)
    fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method="BFGS",
                   options={"gtol": 1e-8, "maxiter": 500})
    if not fit.success and np.linalg.norm(fit.jac, ord=np.inf) > 1e-6:
        raise RuntimeError(f"Probit optimization failed: {fit.message}")
    return float(ndtr(new @ fit.x)[0])

def predict_origin(frame, origin, config=Config(), models=MODELS):
    """Forecast at end of origin month; require matured, delayed training outcomes."""
    origin = pd.Period(origin, freq="M")
    cutoff = origin - config.horizon - config.label_delay
    train = frame.loc[:cutoff]
    if len(train) < 120 or train.y.nunique() != 2:
        raise ValueError(f"Insufficient historical information at {origin}")
    test = frame.loc[origin]
    row = {"origin": str(origin), "target": str(origin + config.horizon),
           "y": int(test.y), "train_end": str(train.index[-1]), "n_train": len(train)}
    for name, columns in models.items():
        row[name] = (fit_probit(train[columns], train.y, test[columns])
                     if columns else float(train.y.mean()))
    return row

def backtest(raw, config=Config(), origins=None):
    frame = features(raw, config)
    origins = pd.period_range(config.start, config.end, freq="M") if origins is None else origins
    if not pd.PeriodIndex(origins, freq="M").isin(frame.index).all():
        raise ValueError("Forecast window contains missing features or targets.")
    return pd.DataFrame([predict_origin(frame, t, config) for t in origins])

def scores(predictions):
    y = predictions.y.to_numpy()
    rows = []
    for name in MODELS:
        p = predictions[name].to_numpy()
        brier = brier_score_loss(y, p)
        ref = brier_score_loss(y, predictions.frequency)
        rows.append({"model":name, "n":len(y), "positives":int(y.sum()),
                     "prevalence":y.mean(), "mean_probability":p.mean(),
                     "brier":brier, "brier_skill":1-brier/ref,
                     "log_loss":log_loss(y, np.clip(p,1e-12,1-1e-12), labels=[0,1]),
                     "roc_auc":roc_auc_score(y,p) if len(set(y))>1 else np.nan,
                     "average_precision":average_precision_score(y,p) if y.sum()>0 else np.nan})
    return pd.DataFrame(rows)

def calibration(predictions):
    """Fixed probability bins, including counts; empty bins are omitted."""
    bins = [0,.05,.10,.20,.35,.50,.75,1.00000001]
    rows = []
    for name in MODELS:
        p = predictions[name]
        grouped = predictions.assign(prob=p, bin=pd.cut(p,bins,right=False,include_lowest=True)).groupby("bin", observed=True)
        for interval, grp in grouped:
            rows.append({"model":name,"bin":str(interval),"n":len(grp),
                         "mean_probability":grp.prob.mean(),"observed_frequency":grp.y.mean()})
    return pd.DataFrame(rows)

def episode_scores(predictions):
    """Summarize each contiguous recession episode in target-month space."""
    p = predictions.copy()
    episode = p.y.ne(p.y.shift()).cumsum()
    rows = []
    for _, group in p[p.y.eq(1)].groupby(episode):
        for name in MODELS:
            rows.append({"episode_start":group.target.iloc[0],"episode_end":group.target.iloc[-1],
                         "model":name,"positive_months":len(group),
                         "mean_probability":group[name].mean(),
                         "max_probability":group[name].max(),
                         "positive_brier":((1-group[name])**2).mean(),
                         "onset_probability":group[name].iloc[0]})
    return pd.DataFrame(rows)

def vintage_backtest(raw, source_dir=ROOT/"data/raw", config=Config()):
    """Semiannual matched-origin macro vintage sensitivity.

    For each origin, replace entire macro history by the available ALFRED
    vintage at that month end; financial series and USREC remain snapshot data.
    """
    rows = []
    for path in sorted(Path(source_dir).glob("alfred_*.csv")):
        vintage = pd.read_csv(path, parse_dates=["observation_date"]).set_index("observation_date")
        vintage.index = vintage.index.to_period("M")
        for col in vintage.columns:
            if not col.startswith("UNRATE_"):
                continue
            date = col.split("_")[1]
            origin = pd.Timestamp(date).to_period("M")
            if pd.Timestamp(date).date() != origin.end_time.date():
                raise ValueError("Vintage isn't the forecast month end.")
            other = f"INDPRO_{date}"
            data = raw.copy()
            data["UNRATE"] = vintage[col].reindex(raw.index)
            data["INDPRO"] = vintage[other].reindex(raw.index)
            frame = features(data, config)
            # Use a matched training sample for both snapshots to isolate revisions.
            latest = features(raw, config).loc[lambda x: x.index.isin(frame.index)]
            if origin not in frame.index:
                raise ValueError(f"Missing vintage predictors at {origin}")
            v = predict_origin(frame, origin, config, {"macro_financial_probit":FEATURES})
            r = predict_origin(latest, origin, config, {"macro_financial_probit":FEATURES})
            rows.append({"origin":str(origin),"target":v["target"],"y":v["y"],"n_train":v["n_train"],
                         "vintage_probability":v["macro_financial_probit"],
                         "latest_probability":r["macro_financial_probit"],
                         "vintage_unemployment_change":frame.loc[origin,"unemployment_change"],
                         "latest_unemployment_change":latest.loc[origin,"unemployment_change"],
                         "vintage_production_growth":frame.loc[origin,"production_growth"],
                         "latest_production_growth":latest.loc[origin,"production_growth"]})
    if not rows:
        raise ValueError("No valid historical-vintage CSVs supplied; use --skip-vintages or see data/README.md.")
    result = pd.DataFrame(rows).sort_values("origin").reset_index(drop=True)
    if result.origin.duplicated().any():
        raise ValueError("Duplicate vintage origins.")
    return result
