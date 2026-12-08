# Use an official, minimal Python image (slim), same version as .python-version and the CI
FROM python:3.14-slim

# uv binary (same tool as in local development and in the CI)
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv

# Disable bytecode caching and force unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
# Use the Python of the image (no download) and copy packages instead of linking them
ENV UV_PYTHON_DOWNLOADS=never
ENV UV_LINK_MODE=copy

# Create a non-root user for security purposes
RUN adduser --disabled-password --gecos '' api-user

# Set working directory
WORKDIR /home/api-user/projet

# Install the exact versions locked in uv.lock (production dependencies only, no test tools)
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache
ENV PATH="/home/api-user/projet/.venv/bin:$PATH"

# Copy source code and models (only required elements in production)
COPY app/ ./app/
COPY models_export/ ./models_export/

# Set permissions for the new user
RUN chown -R api-user:api-user /home/api-user/projet
USER api-user

# Expose API listening port (Render injects its own port through the PORT variable)
ENV PORT=8000
EXPOSE 8000

# Container health check on the /health route (used by Docker; Render uses healthCheckPath)
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')" || exit 1

# Command to run the ASGI server (shell form so that $PORT is expanded)
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT}
