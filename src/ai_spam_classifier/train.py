#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: AI Spam Classifier
File: train.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-03
Updated: 2025-11-03
License: MIT License (see LICENSE file for details)
=

Description:
CLI training script: loads CSV, trains pipeline, evaluates, and saves artifacts.

Usage:
python -m ai_spam_classifier.train --data data/spam_sample.csv

Notes:
- Saves: artifacts/model.joblib, artifacts/metrics.json, artifacts/config.json
=================================================================================================================
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

from . import __version__, CANONICAL_SPAM
from .data import load_dataset
from .model import build_model
from .utils import ensure_dir, save_json, ARTIFACTS_DIR


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train spam classifier")
    p.add_argument("--data", required=True, help="Path to CSV with columns text,label")
    p.add_argument("--spam-label", default=None, help="Label string representing spam in the dataset")
    p.add_argument("--ham-label", default=None, help="Label string representing ham in the dataset")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--max-features", type=int, default=50000)
    p.add_argument("--ngram-max", type=int, default=2)
    p.add_argument("--C", type=float, default=2.0)
    p.add_argument("--epochs", type=int, default=1, help="Compatibility flag (not used for LR)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = load_dataset(args.data, spam_label=args.spam_label, ham_label=args.ham_label)

    X = df["text"].astype(str).values
    y = df["label"].astype(str).values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    model = build_model(
        max_features=args.max_features, ngram_max=args.ngram_max, C=args.C
    )

    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_val)
    report = classification_report(y_val, y_pred, output_dict=True)

    # Probabilities for AUC (LogReg supports predict_proba)
    try:
        y_proba = model.predict_proba(X_val)
        # AUC for spam class vs others (binary)
        pos_idx = list(model.classes_).index(CANONICAL_SPAM)
        auc = roc_auc_score((y_val == CANONICAL_SPAM).astype(int), y_proba[:, pos_idx])
    except Exception:
        auc = None

    cm = confusion_matrix(y_val, y_pred).tolist()

    # Save artifacts
    ensure_dir(ARTIFACTS_DIR)
    joblib.dump(model, ARTIFACTS_DIR / "model.joblib")

    metrics = {
        "version": __version__,
        "report": report,
        "confusion_matrix": cm,
        "roc_auc_spam": auc,
        "n_val": int(len(y_val)),
    }
    save_json(metrics, ARTIFACTS_DIR / "metrics.json")

    config = vars(args)
    save_json(config, ARTIFACTS_DIR / "config.json")

    # Pretty print summary
    print("Training complete. Artifacts in:", ARTIFACTS_DIR)
    print(pd.DataFrame(report).round(3))
    if auc is not None:
        print(f"ROC-AUC (spam): {auc:.3f}")


if __name__ == "__main__":
    main()