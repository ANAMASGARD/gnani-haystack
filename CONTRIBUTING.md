# Contributing

## Development environment

Use Python 3.11–3.13 and uv.

Install the dependencies and run the checks below.

    uv sync --locked --all-extras

## Code quality

Before submitting a pull request, run:

    uv run ruff check .
    uv run ruff format --check .
    uv run pyright
    uv run pytest -m "not integration"

## Integration principles

- Use native Haystack components.
- Prefer the official Gnani Python SDK.
- Avoid duplicate API implementations.
- Use Haystack Secret for credentials.
- Support safe component serialization.
- Never commit API keys or private audio recordings.
- Include unit tests for new features.
- Clearly distinguish mocked tests from live API tests.
- Document differences between model versions.

## Pull requests

Keep changes focused and include relevant tests and documentation.
