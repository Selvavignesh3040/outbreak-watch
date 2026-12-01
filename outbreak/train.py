import json
from datetime import datetime, timezone

import duckdb
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .evaluate import brier, calibration_table, pick_threshold, summarise


def load_features(path=None):
    path = path or config.features_path()
    return duckdb.connect().execute(f"SELECT * FROM read_parquet('{path}')").df()


def split_by_date(df, train_end, valid_end):
    labelled = df[df["surge"].notna()]
    train = labelled[labelled["date"] <= pd.Timestamp(train_end)]
    valid = labelled[(labelled["date"] > pd.Timestamp(train_end)) & (labelled["date"] <= pd.Timestamp(valid_end))]
    test = labelled[labelled["date"] > pd.Timestamp(valid_end)]
    return train, valid, test


def candidate_models():
    return {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, l2_regularization=1.0, random_state=0
        ),
    }


def train(df, train_end=config.TRAIN_END, valid_end=config.VALID_END, models=None):
    train_df, valid_df, test_df = split_by_date(df, train_end, valid_end)
    if min(len(train_df), len(valid_df), len(test_df)) == 0:
        raise ValueError("one of the train / validation / test periods is empty")
    cols = config.FEATURES

    results, fitted = {}, {}
    for name, model in (models or candidate_models()).items():
        model.fit(train_df[cols], train_df["surge"].astype(int))
        valid_scores = model.predict_proba(valid_df[cols])[:, 1]
        threshold = pick_threshold(valid_df["surge"], valid_scores, config.TARGET_RECALL)
        results[name] = {"validation": summarise(valid_df["surge"], valid_scores, threshold), "threshold": threshold}
        fitted[name] = model

    # choose on validation average precision, never on the test set
    best = max(results, key=lambda n: results[n]["validation"]["average_precision"] or 0)
    model, threshold = fitted[best], results[best]["threshold"]
    test_scores = model.predict_proba(test_df[cols])[:, 1]

    # the simple rule a person might use: "cases growing over the last week"
    rule_threshold = pick_threshold(valid_df["surge"], valid_df["growth_7d"], config.TARGET_RECALL)
    baseline = summarise(test_df["surge"], test_df["growth_7d"], rule_threshold)

    by_continent = {}
    for continent, part in test_df.assign(score=test_scores).groupby("continent"):
        if part["surge"].nunique() == 2:
            by_continent[continent] = summarise(part["surge"], part["score"], threshold)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chosen_model": best,
        "threshold": round(threshold, 4),
        "rows": {"train": len(train_df), "validation": len(valid_df), "test": len(test_df)},
        "periods": {
            "train_end": train_end,
            "validation_end": valid_end,
            "test_start": str(test_df["date"].min().date()),
            "test_end": str(test_df["date"].max().date()),
        },
        "validation_by_model": {n: r["validation"] for n, r in results.items()},
        "test": summarise(test_df["surge"], test_scores, threshold),
        "test_brier": brier(test_df["surge"], test_scores),
        "baseline_growth_rule_test": baseline,
        "test_by_continent": by_continent,
        "calibration_test": calibration_table(test_df["surge"], test_scores),
    }
    return model, metrics


def save(model, metrics):
    out = config.artifact_dir()
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


def print_report(m):
    t, b = m["test"], m["baseline_growth_rule_test"]
    row = "{:32}{:>8}{:>9}{:>8}{:>7}{:>7}"
    print(f"\nchosen model: {m['chosen_model']}   threshold: {m['threshold']}")
    rows = m["rows"]
    print(f"rows  train {rows['train']:,}  validation {rows['validation']:,}  test {rows['test']:,}")
    print(f"test period: {m['periods']['test_start']} to {m['periods']['test_end']}\n")
    print(row.format("", "AUROC", "AvgPrec", "Recall", "Spec", "Prec"))
    print(
        row.format(
            "baseline: 7-day growth rule",
            b["auroc"],
            b["average_precision"],
            b["recall"],
            b["specificity"],
            b["precision"],
        )
    )
    print(
        row.format(m["chosen_model"], t["auroc"], t["average_precision"], t["recall"], t["specificity"], t["precision"])
    )
    print(f"\ntest surge rate {t['surge_rate']}   brier score {m['test_brier']}")
    print("\nby continent (test):")
    for name, s in m["test_by_continent"].items():
        print(f"  {name:15} n={s['n']:>6}  auroc={s['auroc']}  recall={s['recall']}  precision={s['precision']}")
