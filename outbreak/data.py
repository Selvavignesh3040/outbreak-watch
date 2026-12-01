import urllib.request

import duckdb

from . import config

# One SQL statement does the heavy lifting: DuckDB reads the 98 MB CSV directly and
# builds lag / rolling features per country with window functions.
FEATURE_SQL = """
WITH base AS (
    SELECT iso_code, continent, location, CAST(date AS DATE) AS date,
           new_cases_smoothed_per_million AS cases,
           new_deaths_smoothed_per_million AS deaths,
           reproduction_rate, positive_rate, stringency_index,
           people_fully_vaccinated_per_hundred AS vaccinated,
           hosp_patients_per_million AS hospitalised,
           population_density, median_age, gdp_per_capita
    FROM read_csv_auto('__CSV__')
    WHERE iso_code NOT LIKE 'OWID_%' AND new_cases_smoothed_per_million IS NOT NULL
),
windowed AS (
    SELECT *,
        CASE WHEN date - LAG(date, 7) OVER (__W__) = 7 THEN LAG(cases, 7) OVER (__W__) END AS cases_7d_ago,
        CASE WHEN date - LAG(date, 14) OVER (__W__) = 14 THEN LAG(cases, 14) OVER (__W__) END AS cases_14d_ago,
        CASE WHEN date - LAG(date, 28) OVER (__W__) = 28 THEN LAG(cases, 28) OVER (__W__) END AS cases_28d_ago,
        CASE WHEN LEAD(date, __H__) OVER (__W__) - date = __H__ THEN LEAD(cases, __H__) OVER (__W__) END AS cases_ahead,
        AVG(cases) OVER (__W__ ROWS BETWEEN 27 PRECEDING AND CURRENT ROW) AS mean_28d,
        STDDEV_SAMP(cases) OVER (__W__ ROWS BETWEEN 27 PRECEDING AND CURRENT ROW) AS std_28d,
        MAX(cases) OVER (__W__ ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS peak_so_far
    FROM base
)
SELECT iso_code, continent, location, date, cases, deaths, reproduction_rate, positive_rate,
       stringency_index, vaccinated, hospitalised, population_density, median_age, gdp_per_capita,
       LN((cases + 1) / (cases_7d_ago + 1)) AS growth_7d,
       LN((cases + 1) / (cases_14d_ago + 1)) AS growth_14d,
       LN((cases + 1) / (cases_28d_ago + 1)) AS growth_28d,
       std_28d / (mean_28d + 1) AS volatility_28d,
       cases / (peak_so_far + 1) AS share_of_peak,
       SIN(2 * PI() * DAYOFYEAR(date) / 365.25) AS season_sin,
       COS(2 * PI() * DAYOFYEAR(date) / 365.25) AS season_cos,
       CASE WHEN cases_ahead IS NULL THEN NULL
            WHEN cases_ahead >= __R__ * cases THEN 1 ELSE 0 END AS surge
FROM windowed
WHERE cases >= __MIN__ AND cases_28d_ago IS NOT NULL
ORDER BY iso_code, date
"""


def download(force=False):
    path = config.raw_csv()
    if path.exists() and not force:
        print(f"already have {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print("downloading the Our World in Data COVID-19 file (about 98 MB)...")
    urllib.request.urlretrieve(config.DATA_URL, path)
    print(f"saved {path}")
    return path


def build_features(csv_path=None, out_path=None):
    csv_path = csv_path or config.raw_csv()
    out_path = out_path or config.features_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sql = (
        FEATURE_SQL.replace("__CSV__", str(csv_path).replace("'", "''"))
        .replace("__W__", "PARTITION BY iso_code ORDER BY date")
        .replace("__H__", str(config.HORIZON_DAYS))
        .replace("__R__", str(config.SURGE_RATIO))
        .replace("__MIN__", str(config.MIN_CASES_PER_MILLION))
    )
    con = duckdb.connect()
    raw_rows = con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{csv_path}')").fetchone()[0]
    con.execute(f"COPY ({sql}) TO '{out_path}' (FORMAT PARQUET)")
    kept = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_path}')").fetchone()[0]
    print(f"{raw_rows:,} raw rows -> {kept:,} scored country-days in {out_path}")
    return kept
