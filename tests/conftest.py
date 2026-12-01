import numpy as np
import pandas as pd
import pytest

from outbreak import api

CONTINENTS = ["Europe", "Asia", "Africa", "Europe", "Asia", "North America", "South America", "Africa"]


def make_fake_owid(path, countries=8, days=520, seed=0):
    """A small stand-in for the OWID file: wavy case curves, so surges really happen."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2020-03-01")
    rows = []
    for i in range(countries):
        t = np.arange(days)
        cases = np.clip(40 + 35 * np.sin(2 * np.pi * (t + i * 17) / 90) + rng.normal(0, 3, days), 1, None)
        for d in range(days):
            rows.append(
                {
                    "iso_code": f"C{i:02d}",
                    "continent": CONTINENTS[i],
                    "location": f"Country {i}",
                    "date": (start + pd.Timedelta(days=d)).strftime("%Y-%m-%d"),
                    "new_cases_smoothed_per_million": cases[d],
                    "new_deaths_smoothed_per_million": cases[d] / 50,
                    "reproduction_rate": 1 + 0.2 * np.sin(d / 20),
                    "positive_rate": 0.05,
                    "stringency_index": 50.0,
                    "people_fully_vaccinated_per_hundred": min(d / 10, 80),
                    "hosp_patients_per_million": cases[d] / 5,
                    "population_density": 100 + i,
                    "median_age": 30 + i,
                    "gdp_per_capita": 10000 + i * 100,
                }
            )
    # an aggregate row that the pipeline must drop
    rows.append({**rows[0], "iso_code": "OWID_WRL", "location": "World", "continent": None})
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTBREAK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OUTBREAK_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    (tmp_path / "data").mkdir()
    make_fake_owid(tmp_path / "data" / "owid-covid-data.csv")
    api.reset()
    yield tmp_path
    api.reset()
