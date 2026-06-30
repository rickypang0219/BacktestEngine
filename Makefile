PYTHON_TARGETS := backtestengine tests main.py scripts/export_data.py vectorized_demo.py

.PHONY: init-dev check fix test freeze

init-dev:
	uv sync --group dev

check:
	@echo "Running static checks..."
	uv run ruff format --check $(PYTHON_TARGETS)
	uv run ruff check $(PYTHON_TARGETS)
	uv run pyright

fix:
	@echo "Formatting and fixing lint issues..."
	uv run ruff format $(PYTHON_TARGETS)
	uv run ruff check --fix $(PYTHON_TARGETS)

test:
	@echo "Running tests..."
	uv run python -m unittest discover -s tests -v

freeze:
	@echo "Locking and exporting dependencies..."
	uv lock
	uv export --locked --no-dev --no-emit-project --no-hashes \
		--format requirements.txt --output-file requirements.txt
	uv export --locked --only-group dev --no-emit-project --no-hashes \
		--format requirements.txt --output-file dev.txt

# Default target
.DEFAULT_GOAL := check
