# OpsPilot

Retrospective marketplace operations intelligence platform. Predicts late-delivery risk on real historical e-commerce data and answers operational questions through an AI agent that calls read-only analytical tools, with every claim traced back to the exact query that produced it.

**Status: Day 1 of a 1-week build. Not yet functional end to end.** This README will be replaced with the full version (architecture, model card, eval results) on the last day of the build.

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
