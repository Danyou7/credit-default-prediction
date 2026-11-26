"""Scoring API: same PD as the offline pipeline, and bad input is rejected with 422."""

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from credit.features import ROOT, load_config

CFG = load_config()
MODEL = ROOT / CFG["final_model"]["path"]
FEATURES = ROOT / CFG["paths"]["feature_table"]
pytestmark = pytest.mark.skipif(
    not (MODEL.exists() and FEATURES.exists()), reason="final model / feature table not built"
)


@pytest.fixture(scope="module")
def client():
    from api.main import app

    with TestClient(app) as c:  # runs the startup that loads the model
        yield c


@pytest.fixture(scope="module")
def applicants() -> pd.DataFrame:
    return pd.read_parquet(FEATURES).sample(20, random_state=0)


def _payload(row: pd.Series, columns: list[str]) -> dict:
    """JSON body for one applicant: NaN becomes null, numpy scalars become Python values."""
    values = row[columns].astype(object).where(row[columns].notna(), None)
    return {
        "features": {k: (v.item() if isinstance(v, np.generic) else v) for k, v in values.items()}
    }


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_api_matches_offline_pipeline(client, applicants):
    from credit.scoring import predict_pd

    artifact = joblib.load(MODEL)
    offline = predict_pd(artifact, applicants)
    for (_, row), expected in zip(applicants.iterrows(), offline):
        body = client.post("/score", json=_payload(row, artifact["columns"])).json()
        assert body["probability_of_default"] == pytest.approx(expected, abs=1e-4)
        assert body["decision"] == ("reject" if expected >= artifact["threshold"] else "approve")
        assert len(body["reasons"]) <= CFG["explain"]["top_reasons"]
        assert all(r["log_odds"] > 0 for r in body["reasons"])


def test_all_features_missing_still_scores(client):
    body = client.post("/score", json={"features": {}}).json()
    assert 0 < body["probability_of_default"] < 1


@pytest.mark.parametrize(
    "features",
    [
        {"CODE_GENDER": "M"},  # sensitive column: not a model input
        {"NOT_A_FEATURE": 1.0},
        {"EXT_SOURCE_2": "high"},  # numeric feature given text
        {"OCCUPATION_TYPE": 3.0},  # categorical feature given a number
    ],
)
def test_bad_input_is_rejected(client, features):
    assert client.post("/score", json={"features": features}).status_code == 422
