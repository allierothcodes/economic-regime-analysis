"""Generate deterministic artificial inputs; no external data or network access."""
from pathlib import Path
import numpy as np
import pandas as pd

SNAPSHOT_NAME = "fred_2026-12-24.csv"  # schema-compatible filename only
SEED = 20261229

def generate_demo(directory):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Demo input directory must be empty; refusing to overwrite data.")
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    dates = pd.period_range("1950-01", "2026-12", freq="M")
    n = len(dates)
    def ar(scale, persistence=.85):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = persistence*x[i-1] + rng.normal(0, scale)
        return x
    cycle = np.zeros(n, dtype=int)
    for i in range(1,n):
        cycle[i] = int(rng.random() < (.76 if cycle[i-1] else .055))
    short = 4 + ar(.22)
    spread = 1.2 + ar(.23)
    funds = 4 + ar(.3)
    unemployment = 6 + ar(.27)
    production = 60 * np.exp(np.cumsum(.002 + rng.normal(0,.008,n)))
    data = pd.DataFrame({"observation_date":dates.to_timestamp().strftime("%Y-%m-%d"),
                         "GS10":short+spread,"TB3MS":short,"FEDFUNDS":funds,
                         "UNRATE":unemployment,"INDPRO":production,"USREC":cycle})
    data.to_csv(directory/SNAPSHOT_NAME,index=False,float_format="%.10g")
    # Independent, artificial vintage revisions; values after each origin are absent.
    cols = {"observation_date":data.observation_date}
    for origin in pd.period_range("1990-01","2024-05",freq="M"):
        if origin.month not in (1,7):
            continue
        date = str(origin.end_time.date())
        u = unemployment + rng.normal(0,.07,n)
        ip = production * np.exp(rng.normal(0,.002,n))
        u[dates > origin] = np.nan
        ip[dates > origin] = np.nan
        cols["UNRATE_"+date] = u
        cols["INDPRO_"+date] = ip
    pd.DataFrame(cols).to_csv(directory/"alfred_synthetic.csv",index=False,float_format="%.10g")
    (directory/"SYNTHETIC.txt").write_text("Artificial demonstration only; seed 20261229. No actual FRED/ALFRED observations.\n")
    return directory
