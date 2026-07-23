# ---- Build stage ----
FROM python:3.12-slim AS builder

WORKDIR /app

# Install uv for fast Python package management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Enable bytecode compilation and disable uv's own Python downloads
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

# Install system deps needed for PyTorch / OpenCV (pulled by ultralytics)
RUN apt-get update && \
    apt-get install --no-install-recommends -y \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency manifests and lockfile first for layer caching
COPY pyproject.toml uv.lock ./

# Install project dependencies (no dev group)
RUN uv sync --frozen --no-dev --no-install-project

# ---- Runtime stage ----
FROM python:3.12-slim AS runtime

WORKDIR /app

# Same system libs needed at runtime
RUN apt-get update && \
    apt-get install --no-install-recommends -y \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy the virtual environment from the builder
COPY --from=builder /app/.venv /app/.venv

# Add venv to PATH so streamlit / python are available directly
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app

# Copy application source
COPY app/ ./app/
COPY .streamlit/ ./.streamlit/

# Copy .env.example as the default env file — override at runtime with a
# real .env or docker-compose environment variables.
COPY .env.example ./.env

EXPOSE 8501

# Streamlit reads STREAMLIT_* env vars; the config.toml already sets
# headless=true, address=0.0.0.0, port=8501
CMD ["streamlit", "run", "app/main.py"]
