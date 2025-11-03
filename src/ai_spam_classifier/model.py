#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: AI Spam Classifier
File: model.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-03
Updated: 2025-11-03
License: MIT License (see LICENSE file for details)
=

Description:
Model factory: builds a sklearn Pipeline (TF–IDF + LogisticRegression) with sensible defaults.

Usage:
from ai_spam_classifier.model import build_model

Notes:
- LogisticRegression provides calibrated probabilities for threshold tuning.
=================================================================================================================
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .features import build_preprocess_fn


def build_model(max_features: int = 50000, ngram_max: int = 2, C: float = 2.0) -> Pipeline:
    preprocess = build_preprocess_fn()
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=preprocess,
                    tokenizer=None,  # use default token pattern
                    token_pattern=r"(?u)\\b\\w+\\b",
                    ngram_range=(1, ngram_max),
                    max_features=max_features,
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    solver="liblinear",
                    class_weight="balanced",
                    max_iter=200,
                    n_jobs=None,
                ),
            ),
        ]
    )