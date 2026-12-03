---
name: python-quality
description: Review or change Python typing, linting, tests and small refactors while keeping CLI and Pydantic contracts.
---

# Python Quality

1. Check `pyproject.toml`, `.flake8` and `Makefile` for current constraints. Trace the public caller and data types before refactoring. Keep Python 3.10 syntax compatibility and preserve CLI error behavior.
2. Reuse existing Pydantic schemas and isolate third-party typing exceptions at the boundary. Add a focused regression when needed to catch a changed behavior existing checks miss.
3. Run `make lint`, `make lint-strict`, `uv run python -m doctest test.md` and a temporary CLI smoke for the affected entry point.

Validate typing, lint, user-visible outputs and error paths. Keep unrelated formatting out of the diff.
