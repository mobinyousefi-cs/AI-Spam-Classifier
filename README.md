# AI Spam Classifier

A clean Python project for classifying **email-like messages** as **spam** or **ham** using only message content.

## Features
- `src/` package layout (`ai_spam_classifier`)
- Robust preprocessing (lowercasing, URL/email/number/user tokenization, HTML stripping, punctuation/whitespace normalization)
- `TfidfVectorizer` + `LogisticRegression` in a single `sklearn` pipeline
- CLI: train, evaluate, and predict from the command line
- FastAPI service: `/predict` and `/healthz`
- Tests with `pytest` and a tiny sample dataset
- Lint & format: Ruff + Black; CI on GitHub Actions

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .[dev]

# Train on provided sample (replace with your dataset later)
python -m ai_spam_classifier.train --data data/spam_sample.csv --epochs 1

# Predict from CLI
python -m ai_spam_classifier.predict --text "Congratulations! You have won $1000. Click here"

# Launch API
uvicorn ai_spam_classifier.api:app --reload
```

## Dataset
Provide any CSV with two columns:

- `text`: raw message content (string)
- `label`: `spam` or `ham`

> Tip: If you have a dataset with labels 0/1 or other names, use the `--spam-label` / `--ham-label` flags in the trainer
> to map your labels to canonical names.

## Project Structure
```
ai-spam-classifier/
├── LICENSE
├── README.md
├── pyproject.toml
├── .editorconfig
├── .gitignore
├── .github/workflows/ci.yml
├── data/
│   └── spam_sample.csv
├── artifacts/            # outputs (model, vectorizer, metrics)
├── src/
│   └── ai_spam_classifier/
│       ├── __init__.py
│       ├── api.py
│       ├── data.py
│       ├── features.py
│       ├── model.py
│       ├── predict.py
│       ├── train.py
│       ├── serve.py
│       └── utils.py
└── tests/
    └── test_training_and_inference.py
```

## Reproducibility
- Deterministic train/val split with a fixed `random_state`
- Version-pinned dependencies in `pyproject.toml`

## Deployment
- Package is installable via `pip install -e .`
- Run API with `uvicorn`
- Containerize by adding a `Dockerfile` (extension: none; file named exactly `Dockerfile`)

## License
MIT — see `LICENSE`.