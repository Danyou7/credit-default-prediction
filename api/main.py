"""Scoring API: calibrated probability of default, decision and the top customer-facing reasons.

Input is one applicant's feature vector (the columns of the feature table, as produced by the
SQL pipeline). Any feature may be omitted or null: the model handles missing values the same way
it did in training. Unknown feature names and wrongly typed values are rejected (HTTP 422).

Run locally:  uvicorn api.main:app --reload    then open http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager

import joblib
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from credit.features import ROOT, load_config
from credit.scoring import (
    group_contributions,
    load_reason_codes,
    predict_pd,
    reasons,
    shap_explanation,
)

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the frozen model, the SHAP explainer and the reason codes once at startup."""
    cfg = load_config()
    artifact = joblib.load(ROOT / cfg["final_model"]["path"])
    prep = artifact["pipeline"].named_steps["prep"]
    cols = {name: list(c) for name, _, c in prep.transformers_ if name in ("num", "cat")}
    state.update(
        cfg=cfg,
        artifact=artifact,
        explainer=shap.TreeExplainer(artifact["pipeline"].named_steps["clf"]),
        rules=load_reason_codes(),
        numeric=cols["num"],
        categorical=cols["cat"],
    )
    yield
    state.clear()


app = FastAPI(title="Credit default scoring", version="1.0", lifespan=lifespan)


class Applicant(BaseModel):
    """One applicant: feature name -> value (number, category text, or null)."""

    # bool: some flags (e.g. EMERGENCYSTATE_MODE) were parsed as booleans by DuckDB in training
    features: dict[str, bool | float | str | None] = Field(
        examples=[{"EXT_SOURCE_2": 0.37, "DAYS_EMPLOYED": -100, "OCCUPATION_TYPE": "Drivers"}]
    )


class Reason(BaseModel):
    code: str
    text: str
    log_odds: float


class Score(BaseModel):
    probability_of_default: float
    decision: str  # "approve" | "reject"
    threshold: float
    reasons: list[Reason]  # top factors that raised the risk, customer-facing wording


def to_frame(features: dict) -> pd.DataFrame:
    """Validate one applicant and build a 1-row frame with the training columns and dtypes."""
    numeric, categorical = state["numeric"], state["categorical"]
    unknown = sorted(set(features) - set(numeric) - set(categorical))
    if unknown:
        raise HTTPException(422, f"unknown features: {unknown}")
    bad = [f for f in numeric if isinstance(features.get(f), str)]
    bad += [
        f
        for f in categorical
        if isinstance(features.get(f), (int, float)) and not isinstance(features.get(f), bool)
    ]
    if bad:
        raise HTTPException(422, f"wrong value type for: {sorted(bad)}")
    row = {c: features.get(c) for c in state["artifact"]["columns"]}
    df = pd.DataFrame([row])
    # dtypes decide which columns the pipeline treats as numeric vs categorical
    df[numeric] = df[numeric].astype(float)
    df[categorical] = df[categorical].astype(object)
    return df


@app.get("/health")
def health() -> dict:
    """Liveness check that also confirms the model is loaded."""
    return {"status": "ok", "model": state["cfg"]["final_model"]["model"]}


@app.post("/score", response_model=Score)
def score(applicant: Applicant) -> Score:
    """Calibrated PD, approve/reject at the cost-optimal threshold, and the top reasons."""
    artifact, k = state["artifact"], state["cfg"]["explain"]["top_reasons"]
    X = to_frame(applicant.features)
    pd_hat = float(predict_pd(artifact, X)[0])
    exp = shap_explanation(artifact, X, state["explainer"])
    row = group_contributions(exp, state["rules"]).iloc[0]
    return Score(
        probability_of_default=round(pd_hat, 4),
        decision="reject" if pd_hat >= artifact["threshold"] else "approve",
        threshold=round(float(artifact["threshold"]), 4),
        reasons=reasons(row, state["rules"], k),
    )
