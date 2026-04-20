# TEP Fault Detection - production inference server
# Multi-stage build keeps the final image small.

# --- Stage 1: build wheels --------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /build
COPY requirements.txt .

# Install only what's needed for inference (skip notebooks, pytest, pyreadr)
RUN pip install --no-cache-dir --upgrade pip && \
    pip wheel --no-cache-dir --wheel-dir /build/wheels \
        torch numpy pandas scikit-learn pyarrow PyYAML \
        fastapi "uvicorn[standard]" pydantic python-multipart

# --- Stage 2: runtime -------------------------------------------------------
FROM python:3.11-slim

# Run as non-root for security
RUN groupadd -r app && useradd -r -g app -d /app -s /sbin/nologin app

WORKDIR /app

# Install wheels
COPY --from=builder /build/wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels

# Copy source
COPY src/          ./src/
COPY static/       ./static/
COPY configs/      ./configs/

# Checkpoint is mounted as a volume at runtime — see docker-compose.yml
# MODEL_CHECKPOINT must point to a file inside the container.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

EXPOSE 8000

USER app

# Health check hits /health every 30s
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request, sys; \
        sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=3).status==200 else 1)"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
