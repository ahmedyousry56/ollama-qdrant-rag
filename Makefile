.PHONY: setup up down run test lint format check

VENV := .venv/bin

setup:
	python3 -m venv .venv
	$(VENV)/pip install -e ".[dev]"

up:
	docker compose up -d

down:
	docker compose down

run:
	$(VENV)/uvicorn app.main:app --reload

test:
	$(VENV)/pytest -v

lint:
	$(VENV)/ruff check app scripts tests

format:
	$(VENV)/ruff check --fix app scripts tests
	$(VENV)/ruff format app scripts tests

check:
	$(VENV)/ruff check app scripts tests
	$(VENV)/ruff format --check app scripts tests
	$(VENV)/pytest -v
