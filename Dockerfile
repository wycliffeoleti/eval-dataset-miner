FROM python:3.12-slim

# uv resolves and installs from the lockfile, so the image gets the same
# dependency set the test suite ran against rather than whatever PyPI serves today.
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv

WORKDIR /app

# Dependency layer first: source changes then rebuild in seconds rather than
# re-resolving the environment every time.
COPY pyproject.toml uv.lock* README.md ./
# The dashboard image needs streamlit; the pipeline images do not, and pulling
# it into every container would triple them for nothing.
ARG EXTRAS=""
RUN uv venv && uv pip install --no-cache psycopg[binary] numpy "scikit-learn>=1.3,<2" \
 && if [ "$EXTRAS" = "dashboard" ]; then uv pip install --no-cache "streamlit>=1.28,<2"; fi

COPY evalmine ./evalmine
COPY migrations ./migrations
RUN uv pip install --no-cache --no-deps .

ENV PATH="/app/.venv/bin:$PATH"
ENTRYPOINT []
CMD ["evalmine", "--help"]
