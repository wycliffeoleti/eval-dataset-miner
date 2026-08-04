FROM python:3.12-slim

# uv resolves and installs from the lockfile, so the image gets the same
# dependency set the test suite ran against rather than whatever PyPI serves today.
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv

WORKDIR /app

# Dependency layer first: source changes then rebuild in seconds rather than
# re-resolving the environment every time.
COPY pyproject.toml uv.lock* README.md ./
RUN uv venv && uv pip install --no-cache psycopg[binary]

COPY evalmine ./evalmine
COPY migrations ./migrations
RUN uv pip install --no-cache --no-deps .

ENV PATH="/app/.venv/bin:$PATH"
ENTRYPOINT []
CMD ["evalmine", "--help"]
