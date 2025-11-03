#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: AI Spam Classifier
File: features.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-03
Updated: 2025-11-03
License: MIT License (see LICENSE file for details)
=

Description:
Text preprocessing and tokenizer-friendly normalizations for English spam detection.

Usage:
from ai_spam_classifier.features import build_preprocess_fn

Notes:
- Lightweight regex-based cleaning; model still uses raw token distribution via TF–IDF.
=================================================================================================================
"""
from __future__ import annotations

import html
import re
from typing import Callable

# Pre-compiled regexes for speed
RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
RE_EMAIL = re.compile(r"\b[\w._%+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
RE_NUMBER = re.compile(r"\b\d+[\d,./-]*\b")
RE_USER = re.compile(r"@\w+")
RE_HTML_TAG = re.compile(r"<[^>]+>")
RE_PUNCT = re.compile(r"[^\w\s]")
RE_MULTI_WS = re.compile(r"\s+")


def build_preprocess_fn() -> Callable[[str], str]:
    def preprocess(text: str) -> str:
        if not isinstance(text, str):
            return ""
        x = html.unescape(text)
        x = x.lower()
        x = RE_HTML_TAG.sub(" ", x)
        x = RE_URL.sub(" <url> ", x)
        x = RE_EMAIL.sub(" <email> ", x)
        x = RE_USER.sub(" <user> ", x)
        x = RE_NUMBER.sub(" <number> ", x)
        x = RE_PUNCT.sub(" ", x)
        x = RE_MULTI_WS.sub(" ", x).strip()
        return x

    return preprocess