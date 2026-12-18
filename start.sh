#!/usr/bin/env sh
set -eu

if [ ! -f "frontend/dist/index.html" ]; then
  echo "Building React frontend..."
  (cd frontend && npm ci && npm run build)
fi

exec uvicorn backend.main:app --host 0.0.0.0 --port "${PORT:-8000}"
