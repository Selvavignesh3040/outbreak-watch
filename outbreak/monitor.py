import json

import numpy as np
import pandas as pd

from . import config
from .train import load_features

DRIFT_FEATURES = [
    "cases",
    "growth_7d",
    "growth_28d",
    "volatility_28d",
    "stringency_index",
    "vaccinated",
    "reproduction_rate",
]


def psi(reference, current, bins=10):
    """Population stability index. Rule of thumb: under 0.1 fine, 0.1-0.25 moderate, over 0.25 large shift."""
    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()
    if len(reference) < bins or len(current) == 0:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    ref_share, cur_share = np.clip(ref_share, 1e-4, None), np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def label(value):
    if np.isnan(value):
        return "n/a"
    return "large" if value > 0.25 else "moderate" if value > 0.1 else "ok"


def missing_rate(values):
    return float(pd.Series(values).isna().mean())


def run(df=None, train_end=config.TRAIN_END, recent_days=365):
    df = load_features() if df is None else df
    reference = df[df["date"] <= pd.Timestamp(train_end)]
    cutoff = df["date"].max() - pd.Timedelta(days=recent_days)
    recent = df[df["date"] > cutoff]

    values, status = {}, {}
    for feature in DRIFT_FEATURES:
        value = psi(reference[feature], recent[feature])
        values[feature] = None if np.isnan(value) else round(value, 3)
        # a feature that used to be reported and now is almost always empty is its own kind of drift
        if missing_rate(recent[feature]) > 0.9 and missing_rate(reference[feature]) < 0.5:
            status[feature] = "no longer reported"
        else:
            status[feature] = label(value)

    report = {
        "reference": f"up to {train_end} ({len(reference):,} rows)",
        "recent": f"{cutoff.date()} to {df['date'].max().date()} ({len(recent):,} rows)",
        "psi": values,
        "status": status,
    }
    out = config.artifact_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "drift_report.json").write_text(json.dumps(report, indent=2))
    return report


def print_report(report):
    print(f"reference: {report['reference']}\nrecent:    {report['recent']}\n")
    for feature, value in report["psi"].items():
        shown = "  n/a" if value is None else f"{value:>5}"
        print(f"  {feature:18} PSI {shown}   {report['status'][feature]}")
