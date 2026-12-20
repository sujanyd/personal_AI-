.PHONY: install dev test lint eval bench serve docker
install:
	pip install -e .
dev:
	pip install -e ".[dev]"
test:
	pytest --cov=jarvis --cov-report=term-missing
lint:
	ruff check src tests && ruff format --check src tests && mypy src
eval:
	python evals/run_eval.py
bench:
	python bench/load_test.py
serve:
	jarvis serve
docker:
	docker compose up --build
