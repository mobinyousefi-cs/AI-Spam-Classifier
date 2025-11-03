#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=================================================================================================================
Project: AI Spam Classifier
File: serve.py
Author: Mobin Yousefi (GitHub: github.com/mobinyousefi-cs)
Created: 2025-11-03
Updated: 2025-11-03
License: MIT License (see LICENSE file for details)
=

Description:
Convenience runner for the FastAPI app using uvicorn.

Usage:
python -m ai_spam_classifier.serve --host 0.0.0.0 --port 8000

Notes:
- Thin wrapper around uvicorn.run.
=================================================================================================================
"""
from __future__ import annotations

import argparse
import uvicorn


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Serve FastAPI app")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    uvicorn.run("ai_spam_classifier.api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()