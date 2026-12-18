import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "docs" / "images"
_DIST_CANDIDATE = PROJECT_ROOT / "frontend" / "dist"
_STATIC_CANDIDATE = PROJECT_ROOT / "backend" / "static"
FRONTEND_DIST_DIR = _DIST_CANDIDATE if _DIST_CANDIDATE.exists() else _STATIC_CANDIDATE


def _parse_origins(raw: str) -> list[str]:
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items or ["*"]


class Settings:
    APP_TITLE: str = os.getenv("VQA_APP_TITLE", "Antigravity VQA API")
    APP_VERSION: str = "1.0.0"
    MAX_IMAGE_MB: int = int(os.getenv("VQA_MAX_IMAGE_MB", "15"))
    MAX_SESSIONS: int = int(os.getenv("VQA_MAX_SESSIONS", "40"))
    PRELOAD_MODELS: bool = os.getenv("VQA_PRELOAD_MODELS", "1").lower() in {
        "1",
        "true",
        "yes",
    }
    CORS_ORIGINS: list[str] = _parse_origins(
        os.getenv(
            "VQA_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://localhost:8000",
        )
    )


settings = Settings()
