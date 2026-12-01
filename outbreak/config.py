import os
from pathlib import Path

DATA_URL = "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv"

HORIZON_DAYS = 14  # how far ahead we look
SURGE_RATIO = 1.5  # surge = cases 14 days from now are at least 1.5x today's
MIN_CASES_PER_MILLION = 5  # quieter than this and we don't score the country

# time based split, so the model is always tested on dates it has never seen
TRAIN_END = "2021-06-30"
VALID_END = "2021-12-31"
TARGET_RECALL = 0.80  # pick the threshold that catches at least 80% of surges

FEATURES = [
    "cases",
    "deaths",
    "growth_7d",
    "growth_14d",
    "growth_28d",
    "volatility_28d",
    "share_of_peak",
    "reproduction_rate",
    "positive_rate",
    "stringency_index",
    "vaccinated",
    "hospitalised",
    "population_density",
    "median_age",
    "gdp_per_capita",
    "season_sin",
    "season_cos",
]


def data_dir() -> Path:
    return Path(os.getenv("OUTBREAK_DATA_DIR", "data"))


def artifact_dir() -> Path:
    return Path(os.getenv("OUTBREAK_ARTIFACT_DIR", "artifacts"))


def raw_csv() -> Path:
    return data_dir() / "owid-covid-data.csv"


def features_path() -> Path:
    return data_dir() / "features.parquet"
