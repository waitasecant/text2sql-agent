ifneq (,$(wildcard .env))
export UV_ENV_FILE := .env
endif

.PHONY: setup lint fmt test check data eval up down costs

setup:
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run pyright
	uv run lint-imports

fmt:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

check: lint test

data:
	uv run python scripts/fetch_bird.py
	uv run python scripts/make_bird_cases.py
	uv run python scripts/build_bird_semantic.py
	uv run python scripts/make_tpcds.py
	uv run python scripts/make_tpcds_cases.py

# Needs LLM_BASE_URL and LLM_MODEL (and LLM_API_KEY for hosted APIs), e.g. from .env
eval:
	uv run evalcore run evals/configs/bird_dev.yaml
	uv run evalcore run evals/configs/tpcds.yaml

up:
	docker compose up --build -d

down:
	docker compose down

costs:
	uv run python -m text2sql.costs
