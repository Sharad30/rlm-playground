# justfile — common rlm-lab tasks. Run `just` to list them.
# Requires `just` (https://github.com/casey/just) and `uv`.

# List available recipes
default:
    @just --list

# Create the venv and install the package (editable) + dev deps
setup:
    uv venv
    uv pip install -e ".[dev]"

# Run the test suite
test *ARGS:
    uv run pytest {{ARGS}}

# Lint with ruff
lint:
    uv run ruff check src tests

# Auto-fix lint + format
fmt:
    uv run ruff check --fix src tests
    uv run ruff format src tests

# Cost/spend report across all runs/
report *ARGS:
    uv run rlm-lab report {{ARGS}}

# Ask the RLM about a document (later milestone)
ask *ARGS:
    uv run rlm-lab ask {{ARGS}}

# Compare RLM vs vanilla baseline (later milestone)
compare *ARGS:
    uv run rlm-lab compare {{ARGS}}
