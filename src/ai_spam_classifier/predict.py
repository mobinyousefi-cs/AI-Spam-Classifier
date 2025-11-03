#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: AI Spam Classifier
File: predict.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-03
Updated: 2025-11-03
License: MIT License (see LICENSE file for details)
=

Description:
CLI for loading a trained model and predicting labels for text strings.

Usage:
python -m ai_spam_classifier.predict --text "win a free prize"
python -m ai_spam_classifier.predict --file messages.txt

Notes:
- Requires artifacts/model.joblib
=================================================================================================================
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from .utils import ARTIFACTS_DIR


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict spam/ham for input text")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text", type=str, help="A single text snippet")
    g.add_argument("--file", type=str, help="Path to a UTF-8 text file with one message per line")
    p.add_argument("--model", default=str(ARTIFACTS_DIR / "model.joblib"), help="Path to model")
    return p.parse_args()


def load_model(path: str):
    return joblib.load(Path(path))


def main() -> None:
    args = parse_args()
    model = load_model(args.model)

    texts: list[str]
    if args.text is not None:
        texts = [args.text]
    else:
        with open(args.file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]

    preds = model.predict(texts)

    try:
        proba = model.predict_proba(texts)
    except Exception:
        proba = None

    for i, t in enumerate(texts):
        label = preds[i]
        if proba is not None:
            conf = max(proba[i])
            print(f"[{label}] {conf:0.3f} :: {t}")
        else:
            print(f"[{label}] :: {t}")


if __name__ == "__main__":
    main()