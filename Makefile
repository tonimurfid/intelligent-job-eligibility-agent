.PHONY: install test lint run clean

install:
	python3 -m pip install -e ".[dev]"

test:
	pytest -v --tb=short

lint:
	ruff check src tests

run:
	uvicorn eligibility_agent.main:app --host 127.0.0.1 --port 8000 --reload

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info src/*.egg-info
