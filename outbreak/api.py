import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import config

app = FastAPI(title="Outbreak Watch", version="0.1")
_state = {}


def load():
    if _state:
        return _state
    features = config.features_path()
    model_file = config.artifact_dir() / "model.joblib"
    metrics_file = config.artifact_dir() / "metrics.json"
    if not (features.exists() and model_file.exists() and metrics_file.exists()):
        raise HTTPException(503, "no model yet: run  python -m outbreak build  and  python -m outbreak train")
    df = pd.read_parquet(features)
    df["date"] = pd.to_datetime(df["date"])  # parquet gives plain dates, we compare timestamps
    _state.update(df=df, model=joblib.load(model_file), metrics=json.loads(metrics_file.read_text()))
    return _state


def reset():
    _state.clear()


class PredictRequest(BaseModel):
    country: str
    date: str | None = None  # YYYY-MM-DD, defaults to the latest date in the data


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": bool(_state) or (config.artifact_dir() / "model.joblib").exists()}


@app.get("/countries")
def countries():
    return sorted(load()["df"]["location"].unique().tolist())


@app.post("/predict")
def predict(request: PredictRequest):
    state = load()
    df = state["df"]
    rows = df[df["location"].str.lower() == request.country.lower()]
    if rows.empty:
        raise HTTPException(404, f"no scored data for '{request.country}' (see /countries)")
    if request.date:
        rows = rows[rows["date"] == pd.Timestamp(request.date)]
        if rows.empty:
            raise HTTPException(404, "no scored row for that date (the country may have been too quiet that day)")
    row = rows.sort_values("date").iloc[[-1]]

    probability = float(state["model"].predict_proba(row[config.FEATURES])[0, 1])
    threshold = state["metrics"]["threshold"]
    r = row.iloc[0]
    return {
        "country": r["location"],
        "date": str(r["date"].date()),
        "surge_probability": round(probability, 3),
        "alert": probability >= threshold,
        "alert_threshold": threshold,
        "meaning": f"chance that cases in {config.HORIZON_DAYS} days are at least {config.SURGE_RATIO}x today's",
        "signals": {
            "cases_per_million": round(float(r["cases"]), 2),
            "growth_7d_log": round(float(r["growth_7d"]), 3),
            "growth_28d_log": round(float(r["growth_28d"]), 3),
        },
        "model": state["metrics"]["chosen_model"],
        "note": "historical public data, for demonstration only. Not a public-health forecast.",
    }
