"""Run all experiments and produce audit-friendly CSVs and publication figures."""
from dataclasses import replace
from pathlib import Path
import argparse
import hashlib
import json
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import scipy
import sklearn
from demo_data import generate_demo
from economic_regime import (ROOT, SNAPSHOT, Config, MODELS, load_fred, backtest,
                             scores, calibration, episode_scores, vintage_backtest)

COLORS = dict(zip(MODELS, ["#777D88", "#087E8B", "#E09F3E", "#915B8D"]))
LABELS = dict(zip(MODELS, ["Historical frequency", "Term spread", "Financial", "Macro + financial"]))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.titleweight":"bold","axes.labelcolor":"#27364A",
                     "text.color":"#27364A","axes.edgecolor":"#CCD3D9","xtick.color":"#45566C",
                     "ytick.color":"#45566C","figure.facecolor":"white","axes.facecolor":"white",
                     "svg.hashsalt":"economic-regime-2026"})

def save(fig, folder, name):
    fig.savefig(folder / f"{name}.svg", bbox_inches="tight", metadata={"Date":None})
    plt.close(fig)

def plots(p, metrics, cal, episodes, vintage, folder, mode):
    prefix = "SYNTHETIC DEMO — " if mode == "synthetic-demo" else ""
    folder.mkdir(parents=True, exist_ok=True)
    dates = pd.PeriodIndex(p.target, freq="M").to_timestamp()
    fig, ax = plt.subplots(figsize=(12,4.2), layout="constrained")
    for start,end in episodes[["episode_start","episode_end"]].drop_duplicates().itertuples(index=False,name=None):
        ax.axvspan(pd.Period(start).start_time,pd.Period(end).end_time,color="#E7E9ED",alpha=.95,zorder=0)
    for name in MODELS:
        ax.plot(dates,p[name],label=LABELS[name],color=COLORS[name],lw=1.15 if name!="frequency" else 1.3,
                linestyle="--" if name=="frequency" else "-",alpha=.9)
    ax.set(title=prefix+"Six-month-ahead recession probabilities", ylabel="Probability", ylim=(-.02,1.02))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.legend(ncol=2,frameon=False,loc="upper right")
    ax.text(.0,-.19,"Target month • Shaded periods: positive target months • "+("Artificial inputs" if prefix else "User-supplied inputs"),
            transform=ax.transAxes,fontsize=9)
    save(fig,folder,"recession_probabilities")

    fig, ax = plt.subplots(figsize=(7.8,4.4), layout="constrained")
    y = np.arange(len(metrics))
    bars=ax.barh(y,metrics.brier,color=[COLORS[x] for x in metrics.model],height=.58)
    ax.set_yticks(y, [LABELS[x] for x in metrics.model])
    ax.invert_yaxis()
    ax.set(title=prefix+"Model probability accuracy",xlabel="Brier score (lower is better)",
           xlim=(0,max(metrics.brier)*1.25))
    ax.axvline(metrics.brier.iloc[0],ls="--",color="#777D88",lw=1)
    ax.bar_label(bars,fmt="%.4f",padding=5,fontsize=10)
    ax.text(.0,-.22,f"{len(p)} monthly forecasts • {int(p.y.sum())} positive target months • {episodes.episode_start.nunique()} distinct episodes",
            transform=ax.transAxes,fontsize=9)
    save(fig,folder,"brier_comparison")

    fig, axes = plt.subplots(2,2,figsize=(9,8),sharex=True,sharey=True, layout="constrained")
    for ax,name in zip(axes.flat,MODELS):
        c=cal[cal.model.eq(name)]
        ax.plot([0,1],[0,1],ls="--",color="#B4BEC8",lw=1)
        ax.scatter(c.mean_probability,c.observed_frequency,s=20+1.2*np.sqrt(c.n)*10,color=COLORS[name],
                   edgecolor="white",linewidth=.8,alpha=.9)
        ax.set(title=LABELS[name],xlim=(-.03,1.03),ylim=(-.03,1.03))
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.grid(alpha=.14)
    fig.suptitle(prefix+"Calibration: observed frequency versus predicted probability",fontsize=15,fontweight="bold")
    fig.supxlabel("Average forecast probability within fixed bins")
    fig.supylabel("Observed recession frequency")
    save(fig,folder,"calibration")

    episode_matrix=episodes.pivot(index="episode_start",columns="model",values="onset_probability")[list(MODELS)]
    fig, ax = plt.subplots(figsize=(10,4.1),layout="constrained")
    im=ax.imshow(episode_matrix.values,aspect="auto",vmin=0,vmax=1,cmap="Blues")
    ax.set_xticks(range(len(MODELS)),[LABELS[m] for m in MODELS])
    ax.set_yticks(range(len(episode_matrix)),episode_matrix.index)
    ax.set(title=prefix+"Probability forecast six months before each episode onset",ylabel="First recession month")
    for i in range(len(episode_matrix)):
        for j in range(len(MODELS)):
            v=episode_matrix.iloc[i,j]
            ax.text(j,i,f"{v:.0%}",ha="center",va="center",color="white" if v>.6 else "#23384A",fontweight="bold")
    fig.colorbar(im,ax=ax,format=matplotlib.ticker.PercentFormatter(1),shrink=.75)
    save(fig,folder,"episode_onsets")

    if vintage is not None:
        fig,ax=plt.subplots(figsize=(6.5,5.5),layout="constrained")
        ax.plot([0,1],[0,1],color="#B4BEC8",ls="--")
        for status,color,name in [(0,"#087E8B","Expansion target"),(1,"#BD6227","Recession target")]:
            v=vintage[vintage.y.eq(status)]
            ax.scatter(v.latest_probability,v.vintage_probability,color=color,label=name,alpha=.8,s=36)
        ax.set(title=prefix+"Vintage versus latest probabilities",xlabel="Latest-vintage macro model",
               ylabel="Historical-vintage macro model",xlim=(-.03,1.03),ylim=(-.03,1.03))
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.legend(frameon=False)
        save(fig,folder,"vintage_comparison")

def safe_output(out):
    out=Path(out).resolve()
    published=(ROOT/"results").resolve()
    if out == published or published in out.parents:
        raise ValueError("Refusing to overwrite published historical summaries.")
    return out


def run(out, include_vintages=True, *, data_dir, mode):
    out=safe_output(out)
    if mode not in ("synthetic-demo","user-supplied-historical"):
        raise ValueError("Specify a valid run mode.")
    data_dir=Path(data_dir).resolve()
    if (data_dir/"SYNTHETIC.txt").exists() != (mode == "synthetic-demo"):
        raise ValueError("Synthetic data must be explicitly distinguished from historical data.")
    out.mkdir(parents=True,exist_ok=True)
    snapshot=data_dir/SNAPSHOT.name
    raw=load_fred(snapshot)
    cfg=Config()
    p=backtest(raw,cfg)
    metrics=scores(p)
    cal=calibration(p)
    episodes=episode_scores(p)
    for name,df in [("predictions",p),("metrics",metrics),("calibration",cal),("episodes",episodes)]:
        df.to_csv(out/f"{name}.csv",index=False,float_format="%.12g")
    variants={"primary":p,"macro_lag_1":backtest(raw,replace(cfg,macro_lag=1)),
              "all_lags_3":backtest(raw,replace(cfg,market_lag=3,macro_lag=3)),
              "label_delay_12":backtest(raw,replace(cfg,label_delay=12)),
              "label_delay_36":backtest(raw,replace(cfg,label_delay=36)),
              "post_1984":p[p.origin.ge("1985-01")],
              "exclude_covid_target_window":p[~p.target.between("2019-07","2021-12")]}
    combined=pd.concat([scores(df).assign(scenario=name) for name,df in variants.items()],ignore_index=True)
    combined.to_csv(out/"sensitivity.csv",index=False,float_format="%.12g")
    vintage=None
    if include_vintages:
        vintage=vintage_backtest(raw, source_dir=data_dir)
        expected=pd.period_range("1990-01",cfg.end,freq="M")
        expected=[str(t) for t in expected if t.month in (1,7)]
        if list(vintage.origin)!=expected:
            raise ValueError("Incomplete semiannual vintage sample")
        vintage.to_csv(out/"vintage_comparison.csv",index=False,float_format="%.12g")
        vsummary={"n":len(vintage),"positives":int(vintage.y.sum()),
            "mean_abs_probability_change":float((vintage.latest_probability-vintage.vintage_probability).abs().mean()),
            "max_abs_probability_change":float((vintage.latest_probability-vintage.vintage_probability).abs().max()),
            "brier_latest":float(((vintage.latest_probability-vintage.y)**2).mean()),
            "brier_historical":float(((vintage.vintage_probability-vintage.y)**2).mean())}
        (out/"vintage_summary.json").write_text(json.dumps(vsummary,indent=2)+"\n")
    plots(p,metrics,cal,episodes,vintage,out/"figures",mode)
    files=[snapshot]+(sorted(data_dir.glob("alfred_*.csv")) if include_vintages else [])
    metadata={"mode":mode,"first_origin":p.origin.iloc[0],"last_origin":p.origin.iloc[-1],
              "first_target":p.target.iloc[0],"last_target":p.target.iloc[-1],
              "n_forecasts":len(p),"recession_months":int(p.y.sum()),
              "episode_count":int(episodes.episode_start.nunique()),
              "config":cfg.__dict__,"versions":{"python":platform.python_version(),"numpy":np.__version__,
                "pandas":pd.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__,
                "matplotlib":matplotlib.__version__},
              "sha256":{str(f.relative_to(data_dir)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    (out/"manifest.json").write_text(json.dumps(metadata,indent=2)+"\n")
    return metrics

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo",action="store_true",help="Run with original synthetic fixtures; no network.")
    source.add_argument("--data-dir",type=Path,help="Directory of independently obtained, permitted local inputs.")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs")
    parser.add_argument("--skip-vintages",action="store_true")
    args=parser.parse_args()
    args.output=safe_output(args.output)
    data_dir=generate_demo(args.output/"demo_inputs") if args.demo else args.data_dir
    mode="synthetic-demo" if args.demo else "user-supplied-historical"
    print("Run mode:",mode)
    print(run(args.output,not args.skip_vintages,data_dir=data_dir,mode=mode).to_string(index=False))
