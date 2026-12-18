"""Modal serverless deployment entrypoint for the VQA FastAPI backend."""

from pathlib import Path
import sys

import modal  # pyright: ignore[reportMissingImports]

PROJECT_ROOT = Path(__file__).resolve().parent

app = modal.App("vqa-backend")
model_cache = modal.Volume.from_name("vqa-model-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "tesseract-ocr",
        "libgl1",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libxrender1",
    )
    .pip_install(
        "torch",
        "torchvision",
        index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "fastapi>=0.115.0",
        "uvicorn[standard]>=0.30.0",
        "python-multipart>=0.0.12",
        "pydantic>=2.0.0",
        "transformers",
        "accelerate",
        "sentencepiece",
        "Pillow",
        "opencv-python-headless",
        "imutils",
        "pytesseract",
        "inflect",
        "num2words",
        "numpy",
        "scikit-learn",
        "webcolors",
        "colorthief",
    )
    .env(
        {
            "VQA_CORS_ORIGINS": "*",
            "VQA_PRELOAD_MODELS": "1",
            "HF_HOME": "/root/.cache/huggingface",
            "TORCH_HOME": "/root/.cache/torch",
        }
    )
    .add_local_dir(PROJECT_ROOT / "backend", remote_path="/app/backend")
    .add_local_dir(PROJECT_ROOT / "modules", remote_path="/app/modules")
    .add_local_dir(PROJECT_ROOT / "utils", remote_path="/app/utils")
    .add_local_dir(PROJECT_ROOT / "data", remote_path="/app/data")
    .add_local_dir(PROJECT_ROOT / "docs/images", remote_path="/app/docs/images")
    .add_local_file(
        PROJECT_ROOT / "knowledge_graph.py",
        remote_path="/app/knowledge_graph.py",
    )
)

frontend_dist = PROJECT_ROOT / "frontend" / "dist"
if frontend_dist.exists():
    image = image.add_local_dir(frontend_dist, remote_path="/app/frontend/dist")


@app.function(
    image=image,
    cpu=4.0,
    memory=8192,
    scaledown_window=300,
    max_containers=1,
    volumes={"/root/.cache": model_cache},
)
@modal.asgi_app()
def fastapi_app():
    import os

    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    from backend.main import app as vqa_api

    return vqa_api
