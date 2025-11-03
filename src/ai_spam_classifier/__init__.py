#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: AI Spam Classifier
File: __init__.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-03
Updated: 2025-11-03
License: MIT License (see LICENSE file for details)
=

Description:
Package initializer, exposes version and common constants.

Usage:
from ai_spam_classifier import __version__

Notes:
- Keeps public surface minimal.
=================================================================================================================
"""

__all__ = ["__version__", "CANONICAL_SPAM", "CANONICAL_HAM"]

__version__ = "0.1.0"

CANONICAL_SPAM = "spam"
CANONICAL_HAM = "ham"