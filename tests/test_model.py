import numpy as np

from outbreak import config, data, monitor, train
from outbreak.evaluate import pick_threshold, summarise


def test_pick_threshold_reaches_the_recall_target():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.4, 0.6, 0.3, 0.2, 0.2, 0.1, 0.1])
    threshold = pick_threshold(y, scores, min_recall=0.75)
    assert summarise(y, scores, threshold)["recall"] >= 0.75


def test_summarise_counts_are_consistent():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    s = summarise(y, scores, 0.5)
    assert s["recall"] == 0.5 and s["specificity"] == 0.5 and s["precision"] == 0.5


def test_time_split_never_overlaps(workspace):
    data.build_features()
    train_df, valid_df, test_df = train.split_by_date(train.load_features(), "2020-12-31", "2021-03-31")
    assert train_df["date"].max() < valid_df["date"].min()
    assert valid_df["date"].max() < test_df["date"].min()


def test_training_end_to_end(workspace):
    data.build_features()
    model, metrics = train.train(train.load_features(), train_end="2020-12-31", valid_end="2021-03-31")
    assert metrics["chosen_model"] in {"logistic_regression", "gradient_boosting"}
    assert metrics["periods"]["test_start"] > "2021-03-31"
    assert 0 <= metrics["test"]["auroc"] <= 1
    assert metrics["test"]["auroc"] > 0.6  # the synthetic waves are learnable
    assert "baseline_growth_rule_test" in metrics and metrics["calibration_test"]
    train.save(model, metrics)
    assert (config.artifact_dir() / "model.joblib").exists()


def test_psi_is_small_for_the_same_data_and_large_for_shifted_data():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 5000)
    assert monitor.psi(base, rng.normal(0, 1, 5000)) < 0.05
    assert monitor.psi(base, rng.normal(2, 1, 5000)) > 0.25


def test_monitor_flags_a_feature_that_stopped_being_reported(workspace):
    data.build_features()
    df = train.load_features()
    df.loc[df["date"] > df["date"].max() - np.timedelta64(365, "D"), "stringency_index"] = np.nan
    report = monitor.run(df, train_end="2020-06-30")
    assert report["status"]["stringency_index"] == "no longer reported"
