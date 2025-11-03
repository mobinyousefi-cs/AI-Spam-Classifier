#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: AI Spam Classifier
File: utils.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-03
Updated: 2025-11-03
License: MIT License (see LICENSE file for details)
=

Description:
Helper utilities: paths, IO, JSON helpers, and seed setup.

Usage:
from ai_spam_classifier.utils import ensure_dir, save_json

Notes:
- Artifacts root defaults to ./artifacts.
=================================================================================================================
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

ARTIFACTS_DIR = Path(os.getenv("ASC_ARTIFACTS_DIR", "artifacts"))


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(obj: Dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)