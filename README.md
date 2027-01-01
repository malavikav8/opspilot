# OpsPilot

Retrospective marketplace operations intelligence platform. Predicts late-delivery risk on real historical e-commerce data and answers operational questions through an AI agent that calls read-only analytical tools, with every claim traced back to the exact query that produced it.

**Status: build day 3 of 7. Not yet functional end to end.** Data validation, central configuration and the database access layer are in place. No model, agent or UI yet, and the read-only enforcement in `src/db/engine.py` is still unverified against a live Postgres instance. This README will be replaced with the full version (architecture, model card, eval results) on the last day of the build.

## Scope

Retrospective analysis only, on historical data. This project does not predict order cancellation or non-fulfilment, only late-delivery risk among orders that are eventually delivered. No live data ingestion, no synthetic business data, no fabricated business-impact claims.

## Data

Built on the [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), ~100K orders, 2016-2018, licensed CC BY-NC-SA 4.0. This repository does not redistribute the raw data. See `data/raw/README.md` for how to get it.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in DATABASE_URL and GEMINI_API_KEY
pytest
```

Verify each layer independently. None of these print a secret:

```bash
python -m src.config                  # configuration loaded, values masked
python -m src.db.engine               # database reachable, reports server version
python -m src.ingestion.validate_data # data quality report over the 9 source files
```

Tests that need a live database or the Olist CSVs skip themselves when those are absent, so `pytest` passes on a fresh clone. Check the skip reasons with `pytest -rs` to see what isn't being covered.
