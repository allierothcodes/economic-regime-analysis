"""Independently check a generated forecast table using statsmodels in original units."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from economic_regime import ROOT, SNAPSHOT, MODELS, Config, load_fred, features, scores

def verify(data_dir, results, check_published=False):
    data_dir, results = Path(data_dir), Path(results).resolve()
    if results == (ROOT/"results").resolve() or (ROOT/"results").resolve() in results.parents:
        raise ValueError("Use generated results, not the archived published summaries.")
    raw=load_fred(data_dir/SNAPSHOT.name)
    saved=pd.read_csv(results/"predictions.csv")
    manifest=json.loads((results/"manifest.json").read_text())
    mode=manifest["mode"]
    assert (data_dir/"SYNTHETIC.txt").exists() == (mode=="synthetic-demo")
    for name, expected in manifest["sha256"].items():
        assert hashlib.sha256((data_dir/name).read_bytes()).hexdigest()==expected, name
    cfg=Config(**manifest["config"])
    f=features(raw,cfg)
    expected_origins=pd.period_range(cfg.start,cfg.end,freq="M").astype(str)
    assert saved.origin.tolist()==expected_origins.tolist()
    discrepancies={name:0.0 for name in MODELS}
    for row in saved.itertuples(index=False):
        t=pd.Period(row.origin,freq="M")
        train=f.loc[:t-cfg.horizon-cfg.label_delay]
        assert row.y==raw.loc[t+cfg.horizon,"USREC"]
        assert row.n_train==len(train)
        assert row.target==str(t+cfg.horizon)
        assert row.train_end==str(train.index[-1])
        for name,columns in MODELS.items():
            if not columns:
                expected=train.y.mean()
            else:
                x=sm.add_constant(train[columns].to_numpy(),has_constant="add")
                x_new=np.r_[1,f.loc[t,columns].to_numpy()][None,:]
                fit=sm.Probit(train.y.to_numpy(),x).fit(disp=0,maxiter=200)
                if not fit.mle_retvals["converged"]:
                    raise RuntimeError(f"Independent model did not converge: {t}, {name}")
                expected=fit.predict(x_new)[0]
            discrepancies[name]=max(discrepancies[name],abs(expected-getattr(row,name)))
    assert max(discrepancies.values())<2e-6, discrepancies
    pd.testing.assert_frame_equal(scores(saved),pd.read_csv(results/"metrics.csv"),
                                  check_dtype=False,rtol=1e-6,atol=1e-8)
    if check_published:
        assert mode=="user-supplied-historical"
        archived=json.loads((ROOT/"results/manifest.json").read_text())
        for name,expected in archived["sha256"].items():
            assert hashlib.sha256((data_dir/Path(name).name).read_bytes()).hexdigest()==expected, name
        for name in ("metrics","calibration","episodes","sensitivity"):
            pd.testing.assert_frame_equal(pd.read_csv(results/f"{name}.csv"),
                pd.read_csv(ROOT/"results"/f"{name}.csv"),check_dtype=False,rtol=1e-5,atol=2e-6)
        v=json.loads((results/"vintage_summary.json").read_text())
        old=json.loads((ROOT/"results/vintage_summary.json").read_text())
        assert v.keys()==old.keys() and all(np.isclose(v[k],old[k],rtol=1e-5,atol=2e-6) for k in old)
    report={"status":"passed","mode":mode,"method":"Independent statsmodels Probit; Newton optimizer",
            "origins_verified":len(saved),"probabilities_verified":len(saved)*len(MODELS),
            "tolerance_absolute":2e-6,"max_absolute_difference":discrepancies,
            "published_snapshot_compared":check_published}
    (results/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--check-published",action="store_true")
    args=parser.parse_args()
    verify(args.data_dir,args.results,args.check_published)
