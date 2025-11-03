#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: AI Spam Classifier
File: data.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-03
Updated: 2025-11-03
License: MIT License (see LICENSE file for details)
=

Description:
CSV dataset loader for spam classification with schema normalization.

Usage:
from ai_spam_classifier.data import load_dataset

Notes:
- Expects columns: text, label. Use remap_labels for custom label names.
=================================================================================================================
"""
from __future__ import annotations

import pandas as pd
from typing import Tuple, Dict

from . import CANONICAL_HAM, CANONICAL_SPAM


def remap_labels(df: pd.DataFrame, spam_label: str, ham_label: str) -> pd.DataFrame:
    mapping = {spam_label: CANONICAL_SPAM, ham_label: CANONICAL_HAM}
    df = df.copy()
    df["label"] = df["label"].map(mapping).fillna(df["label"])
    return df


def load_dataset(path: str, spam_label: str | None = None, ham_label: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns {required}, got {set(df.columns)}")
    df = df.dropna(subset=["text", "label"])  # basic hygiene
    if spam_label and ham_label:
        df = remap_labels(df, spam_label=spam_label, ham_label=ham_label)
    return df[["text", "label"]]