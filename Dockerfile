# ---- Stage 1: Build React Frontend ----
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend

COPY frontend/package*.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build


# ---- Stage 2: FastAPI + VQA Runtime ----
FROM python:3.10-slim AS runtime

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    HF_HOME=/tmp/huggingface \
    TORCH_HOME=/tmp/torch \
    VQA_PRELOAD_MODELS=1 \
    VQA_CORS_ORIGINS="*"

WORKDIR /app

# System dependencies for OpenCV and Tesseract OCR
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-optimized PyTorch (smaller/faster for free CPU hosts like HF Spaces) and server/ML deps
RUN pip install --upgrade pip \
    && pip install --index-url "${TORCH_INDEX_URL}" torch torchvision \
    && pip install \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.30.0" \
    "python-multipart>=0.0.12" \
    "pydantic>=2.0.0" \
    "transformers" \
    "accelerate" \
    "sentencepiece" \
    "Pillow" \
    "opencv-python-headless" \
    "imutils" \
    "pytesseract" \
    "inflect" \
    "num2words" \
    "numpy" \
    "scikit-learn" \
    "webcolors" \
    "colorthief"

# Copy application code, models, and sample images
COPY backend/ ./backend/
COPY modules/ ./modules/
COPY utils/ ./utils/
COPY knowledge_graph.py ./knowledge_graph.py
COPY data/ ./data/
COPY docs/images/ ./docs/images/

# Copy compiled React SPA from builder
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Ensure writable cache/app paths for non-root containers (e.g., Hugging Face Spaces UID 1000)
RUN mkdir -p /tmp/huggingface /tmp/torch && chmod -R 777 /app /tmp/huggingface /tmp/torch

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:${PORT}/api/health || exit 1

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
