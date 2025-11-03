#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: AI Spam Classifier
File: api.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-03
Updated: 2025-11-03
License: MIT License (see LICENSE file for details)
=

Description:
FastAPI app exposing /predict and /healthz endpoints.

Usage:
uvicorn ai_spam_classifier.api:app --reload

Notes:
- Loads model from artifacts/model.joblib at startup.
=================================================================================================================
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .utils import ARTIFACTS_DIR


class PredictRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1, description="List of raw messages")


class PredictResponse(BaseModel):
    labels: List[str]
    probabilities: Optional[List[float]] = None


def load_model_or_raise() -> object:
    model_path = ARTIFACTS_DIR / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train first: python -m ai_spam_classifier.train --data <csv>"
        )
    return joblib.load(model_path)


app = FastAPI(title="AI Spam Classifier", version="0.1.0")
model = None


@app.on_event("startup")
def _startup() -> None:
    global model
    model = load_model_or_raise()


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    labels = model.predict(req.texts).tolist()

    proba_list: Optional[List[float]] = None
    try:
        proba = model.predict_proba(req.texts)
        proba_list = proba.max(axis=1).tolist()
    except Exception:
        proba_list = None

    return PredictResponse(labels=labels, probabilities=proba_list)