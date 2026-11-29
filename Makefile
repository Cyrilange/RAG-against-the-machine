.DEFAULT_GOAL := setup

.PHONY: setup help install run debug clean lint lint-strict

setup: install

setup help:
	@printf '\nAvailable commands\n\n'
	@printf '  %-20s %s\n' \
		'make' 'Install dependencies and show this list.' \
		'make help' 'Show this list.' \
		'make install' 'Install dependencies with uv.' \
		'make run' 'Run the CLI. Pass arguments via ARGS.' \
		'make debug' 'Run the CLI in pdb. Pass arguments via ARGS.' \
		'make clean' 'Remove generated Python caches.' \
		'make lint' 'Run Flake8 and mypy.' \
		'make lint-strict' 'Run Flake8 and mypy in strict mode.'
	@printf "\nExample: make run ARGS='index --max_chunk_size 1200'\n"

install:
	uv sync

run:
	@PAGER=cat uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	find src -depth -type d -name '__pycache__' -exec rm -rf {} +
	rm -rf -- .mypy_cache .pytest_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict
