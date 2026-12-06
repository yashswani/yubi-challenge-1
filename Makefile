.PHONY: setup test test-all lint run run-local bench bench-quick wordcount check-submission check-submission-final

IMAGE_NAME := yubi-bond:latest

setup:
	uv sync

test:
	uv run --frozen pytest

test-all:
	uv run --frozen pytest -m ""

lint:
	uv run --frozen ruff check src tests scripts

run:
	docker build -t $(IMAGE_NAME) .
	docker run --rm $(IMAGE_NAME)

run-local:
	uv run --frozen --no-dev python -m yubi_bond --demo

bench:
	uv run --frozen python scripts/benchmark.py --full --write-docs docs/BENCHMARKS.md

bench-quick:
	uv run --frozen python -m yubi_bond --benchmark

wordcount:
	uv run --frozen python scripts/wordcount.py SUBMISSION.md

check-submission:
	uv run --frozen python scripts/check_submission.py SUBMISSION.md

check-submission-final:
	uv run --frozen python scripts/check_submission.py --final SUBMISSION.md
