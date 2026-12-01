import pandas as pd

from outbreak import config, data
from outbreak.train import load_features


def test_features_are_built_and_aggregates_dropped(workspace):
    kept = data.build_features()
    df = load_features()
    assert kept == len(df) > 0
    assert not df["iso_code"].str.startswith("OWID_").any()
    assert set(config.FEATURES) <= set(df.columns)
    assert set(df["surge"].dropna().unique()) <= {0, 1}


def test_quiet_days_are_not_scored(workspace):
    data.build_features()
    assert (load_features()["cases"] >= config.MIN_CASES_PER_MILLION).all()


def test_surge_label_matches_a_hand_calculation(workspace):
    data.build_features()
    features = load_features()
    raw = pd.read_csv(config.raw_csv(), parse_dates=["date"])
    country = raw[raw["location"] == "Country 0"].set_index("date")["new_cases_smoothed_per_million"]

    row = features[(features["location"] == "Country 0") & features["surge"].notna()].iloc[50]
    today = country[row["date"]]
    ahead = country[row["date"] + pd.Timedelta(days=config.HORIZON_DAYS)]
    assert row["surge"] == int(ahead >= config.SURGE_RATIO * today)


def test_last_days_have_no_label_so_they_never_leak_into_training(workspace):
    data.build_features()
    df = load_features()
    last = df["date"].max()
    assert df[df["date"] > last - pd.Timedelta(days=config.HORIZON_DAYS)]["surge"].isna().all()
