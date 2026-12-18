# Start the deploy-ready VQA server (FastAPI + built React SPA)
$ErrorActionPreference = "Stop"

if (-not (Test-Path "frontend/dist/index.html")) {
    Write-Host "Building React frontend..."
    Push-Location frontend
    npm install
    npm run build
    Pop-Location
}

Write-Host "Starting Antigravity VQA server on http://127.0.0.1:8000 ..."
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
