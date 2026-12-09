# =====================================================================
# STAGE 1: Builder (Install dependencies and compile wheels)
# =====================================================================
FROM python:3.13-slim AS builder

WORKDIR /app

# Build essentials for scikit-learn, XGBoost, numpy compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first to leverage Docker layer caching
COPY requirements.txt .

RUN pip install --upgrade pip
# Install CPU-only PyTorch (much smaller than CUDA build) + other deps
RUN pip install --no-cache-dir \
    torch==2.13.0+cpu --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# =====================================================================
# STAGE 2: Final Runtime Environment
# =====================================================================
FROM python:3.13-slim AS runner

WORKDIR /app

# Runtime libs: libgomp1 for OpenMP (sklearn/XGBoost), not TensorFlow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy project structure (entry-point scripts + src package + config)
COPY main.py predict.py ./
COPY src/ ./src/
COPY config/ ./config/

# Directory for serialized artifacts (mounted as volume in production)
RUN mkdir -p results/best_pipeline

# Non-root user
RUN useradd -u 8888 appuser && chown -R appuser:appuser /app
USER appuser

ENV PYTHONUNBUFFERED=1

# Default: run inference on the serialized pipeline
CMD ["python", "predict.py"]
