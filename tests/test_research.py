import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from demo_data import generate_demo
from economic_regime import (Config, FEATURES, MODELS, ROOT, load_fred, features, fit_probit,
                             predict_origin, backtest, scores, calibration, episode_scores, vintage_backtest)

@pytest.fixture(scope="module")
def demo_dir(tmp_path_factory):
    return generate_demo(tmp_path_factory.mktemp("synthetic_inputs"))

@pytest.fixture(scope="module")
def raw(demo_dir):
    return load_fred(demo_dir/"fred_2026-12-24.csv")

def test_feature_timing_and_target(raw):
    f=features(raw)
    t=pd.Period("2000-01")
    assert f.loc[t,"term_spread"] == pytest.approx(raw.loc[t-1,"GS10"]-raw.loc[t-1,"TB3MS"])
    assert f.loc[t,"policy_change"] == pytest.approx(raw.loc[t-1,"FEDFUNDS"]-raw.loc[t-13,"FEDFUNDS"])
    assert f.loc[t,"unemployment_change"] == pytest.approx(raw.loc[t-2,"UNRATE"]-raw.loc[t-5,"UNRATE"])
    assert f.loc[t,"production_growth"] == pytest.approx(100*np.log(raw.loc[t-2,"INDPRO"]/raw.loc[t-14,"INDPRO"]))
    assert f.loc[t,"y"] == raw.loc[t+6,"USREC"]

def test_missing_month_not_silently_skipped(raw):
    t=pd.Period("2000-01")
    changed=raw.copy()
    changed.loc[t-1,"GS10"]=np.nan
    assert t not in features(changed).index
    with pytest.raises(ValueError, match="missing"):
        backtest(changed,origins=[t])

def test_training_label_embargo_and_frequency(raw):
    f=features(raw); t=pd.Period("2007-06")
    row=predict_origin(f,t)
    assert row["train_end"]==str(t-6-24)
    assert row["n_train"]==len(f.loc[:t-30])
    assert row["frequency"]==pytest.approx(f.loc[:t-30,"y"].mean())

def test_future_perturbation_cannot_change_prediction(raw):
    t=pd.Period("2007-06"); original=predict_origin(features(raw),t)
    changed=raw.copy()
    changed.loc[t:,"GS10"]+=100
    changed.loc[t:,"INDPRO"]*=20
    changed.loc[t:,"UNRATE"]+=20
    changed.loc[t-23:,"USREC"]=1-changed.loc[t-23:,"USREC"]
    altered=predict_origin(features(changed),t)
    for name in MODELS:
        assert original[name]==pytest.approx(altered[name],abs=1e-12)

def test_probit_independent_statsmodels(raw):
    f=features(raw)
    for origin in ("1976-01","1980-07","1990-07","2007-07","2020-01","2024-05"):
        t=pd.Period(origin)
        train=f.loc[:t-30]
        for columns in (MODELS["term_probit"],FEATURES):
            x=train[columns].to_numpy(); test=f.loc[t,columns].to_numpy()
            mean,scale=x.mean(0),x.std(0)
            model=sm.Probit(train.y.to_numpy(),sm.add_constant((x-mean)/scale)).fit(disp=0,maxiter=200)
            expected=model.predict(np.r_[1,(test-mean)/scale][None,:])[0]
            actual=fit_probit(x,train.y,test)
            assert actual==pytest.approx(expected,abs=2e-6)

def test_metrics_and_calibration():
    p=pd.DataFrame({"y":[0,1,1,0], **{m:[.2,.8,.8,.2] for m in MODELS}})
    s=scores(p)
    assert np.allclose(s.brier,.04)
    assert np.allclose(s.roc_auc,1)
    assert np.allclose(s.brier_skill,0)
    c=calibration(p)
    assert (c.groupby("model").n.sum()==4).all()
    assert c.mean_probability.between(0,1).all()

def test_generated_predictions_and_metrics(raw):
    p=backtest(raw, origins=pd.period_range("2000-01","2001-12",freq="M"))
    assert len(p)==24 and p.origin.is_unique
    assert pd.PeriodIndex(p.target,freq="M").equals(pd.PeriodIndex(p.origin,freq="M")+6)
    assert (pd.PeriodIndex(p.train_end,freq="M") <= pd.PeriodIndex(p.origin,freq="M")-30).all()
    assert p[list(MODELS)].apply(lambda x:x.between(0,1)).all().all()
    assert scores(p).n.eq(24).all()

def test_demo_is_deterministic_and_separate(demo_dir,tmp_path):
    second=generate_demo(tmp_path/"second")
    for name in ("fred_2026-12-24.csv","alfred_synthetic.csv","SYNTHETIC.txt"):
        assert (demo_dir/name).read_bytes()==(second/name).read_bytes()
    assert not (ROOT/"data/raw").exists()
    with pytest.raises(ValueError,match="empty"):
        generate_demo(second)

def test_vintage_matches_dates_and_probabilities(raw,demo_dir):
    v=vintage_backtest(raw,source_dir=demo_dir)
    assert len(v)==69 and v.origin.is_unique
    assert set(pd.PeriodIndex(v.origin,freq="M").month)=={1,7}
    assert v[["vintage_probability","latest_probability"]].apply(lambda x:x.between(0,1)).all().all()
    assert (v.vintage_probability-v.latest_probability).abs().max()>0

def test_small_backtest_is_repeatable(raw):
    origins=pd.PeriodIndex(["1976-01","1980-10","1990-07","2002-04","2024-05"],freq="M")
    p=backtest(raw,origins=origins)
    pd.testing.assert_frame_equal(p,backtest(raw,origins=origins))
    
def test_archived_historical_summary():
    m=json.loads((ROOT/"results/manifest.json").read_text())
    s=pd.read_csv(ROOT/"results/metrics.csv")
    assert m["n_forecasts"]==581 and m["recession_months"]==58 and m["episode_count"]==6
    assert list(s.model)==list(MODELS) and s.n.eq(581).all()
    assert s.positives.eq(58).all()
    assert len(m["sha256"])==13
    assert not (ROOT/"results/predictions.csv").exists()
    assert not (ROOT/"results/vintage_comparison.csv").exists()
