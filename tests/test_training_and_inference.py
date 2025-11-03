#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: AI Spam Classifier
File: test_training_and_inference.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-03
Updated: 2025-11-03
License: MIT License (see LICENSE file for details)
=

Description:
End-to-end smoke test: train on sample CSV, check artifacts, and run a prediction.

Usage:
pytest -q

Notes:
- Keeps runtime minimal for CI.
=================================================================================================================
"""
from __future__ import annotations

import os
from pathlib import Path

import joblib

from ai_spam_classifier.train import main as train_main
from ai_spam_classifier.predict import load_model


def test_train_and_predict(tmp_path: Path, monkeypatch):
    # Use temp artifacts dir
    monkeypatch.setenv("ASC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))

    # Train
    data_path = Path("data/spam_sample.csv")
    assert data_path.exists()
    os.system(
        f"python -m ai_spam_classifier.train --data {data_path} --epochs 1 --test-size 0.4 --random-state 0"
    )

    model_path = tmp_path / "artifacts" / "model.joblib"
    assert model_path.exists()

    model = load_model(str(model_path))
    preds = model.predict(["You have won a prize!", "Let's have lunch tomorrow."])
    assert len(preds) == 2
    assert set(preds).issubset({"spam", "ham"})