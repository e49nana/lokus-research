# Convenience targets for common tasks.
# Run `make help` to see the full list.

.PHONY: help test test-fast lint format clean install

help:
	@echo "Available targets:"
	@echo "  install     Install dev dependencies"
	@echo "  test        Run the full test suite (verbose)"
	@echo "  test-fast   Run tests quietly, stop at first failure"
	@echo "  lint        Run ruff on src/ and tests/"
	@echo "  format      Format code with black"
	@echo "  clean       Remove build artifacts and caches"

install:
	pip install -r requirements.txt
	pip install pytest ruff black

test:
	pytest tests/ -v

test-fast:
	pytest tests/ -x -q

lint:
	ruff check src/ tests/

format:
	black src/ tests/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
