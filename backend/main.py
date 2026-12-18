from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.config import FRONTEND_DIST_DIR, settings
from backend.schemas import (
    AnalyzeResponse,
    AnswerMode,
    AskRequest,
    AskResponse,
    HealthResponse,
    OneShotVQAResponse,
    SampleImageOut,
)
from backend.vqa_service import vqa_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if settings.PRELOAD_MODELS:
        vqa_service.warmup_async()
    yield


app = FastAPI(
    title=settings.APP_TITLE,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=("*" not in settings.CORS_ORIGINS),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return vqa_service.health()


@app.get("/api/samples", response_model=list[SampleImageOut])
async def list_samples() -> list[SampleImageOut]:
    return vqa_service.list_samples()


@app.get("/api/samples/{sample_id}/image")
async def get_sample_image(sample_id: str) -> FileResponse:
    path = vqa_service.get_sample_path(sample_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(path, media_type="image/jpeg")


@app.post("/api/analyze", response_model=AnalyzeResponse)                  #1
async def analyze_image(
    file: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
) -> AnalyzeResponse:
    if file is not None:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        max_bytes = settings.MAX_IMAGE_MB * 1024 * 1024
        if len(raw) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds maximum allowed size of {settings.MAX_IMAGE_MB} MB.",
            )
        filename = file.filename or "upload.jpg"
    elif sample_id:
        sample_path = vqa_service.get_sample_path(sample_id)
        if sample_path is None:
            raise HTTPException(status_code=404, detail=f"Unknown sample '{sample_id}'.")
        raw = sample_path.read_bytes()
        filename = sample_path.name
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide either an image file or a sample_id.",
        )

    try:
        return await run_in_threadpool(vqa_service.analyze_image, raw, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Image analysis failed: {exc}") from exc


@app.post("/api/ask", response_model=AskResponse)                     # after asking question
async def ask_question(payload: AskRequest) -> AskResponse:
    try:
        return await run_in_threadpool(
            vqa_service.answer_question,
            payload.session_id,
            payload.question,
            payload.mode,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Question answering failed: {exc}") from exc


@app.post("/api/vqa", response_model=OneShotVQAResponse)
async def one_shot_vqa(
    question: str = Form(...),
    mode: AnswerMode = Form(default="auto"),
    file: UploadFile = File(...),
) -> OneShotVQAResponse:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        analysis = await run_in_threadpool(
            vqa_service.analyze_image,
            raw,
            file.filename or "upload.jpg",
        )
        qa = await run_in_threadpool(
            vqa_service.answer_question,
            analysis.session_id,
            question,
            mode,
        )
        return OneShotVQAResponse(analysis=analysis, qa=qa)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"VQA request failed: {exc}") from exc


@app.get("/api/sessions/{session_id}", response_model=AnalyzeResponse)
async def get_session(session_id: str) -> AnalyzeResponse:
    summary = vqa_service.get_session_summary(session_id)
    if summary is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return summary


@app.get("/api/sessions/{session_id}/image")                                    #image showing
async def get_session_image(session_id: str) -> Response:
    session = vqa_service.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return Response(
        content=session.original_jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.get("/api/sessions/{session_id}/annotated")
async def get_session_annotated_image(session_id: str) -> Response:
    session = vqa_service.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return Response(
        content=session.annotated_jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


def mount_frontend_spa(target_app: FastAPI) -> None:
    """Mount compiled React SPA assets and root route."""
    dist_dir = FRONTEND_DIST_DIR
    if not dist_dir.exists():
        alt = Path(__file__).resolve().parent / "static"
        if alt.exists():
            dist_dir = alt

    print(
        f"[VQA] dist_dir={dist_dir} exists={dist_dir.exists()} root_items={sorted(p.name for p in dist_dir.parent.parent.iterdir()) if dist_dir.parent.parent.exists() else []}",
        flush=True,
    )

    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
        target_app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    fonts_dir = dist_dir / "fonts"
    if fonts_dir.exists():
        target_app.mount("/fonts", StaticFiles(directory=str(fonts_dir)), name="fonts")

    @target_app.get("/", include_in_schema=False)
    async def serve_index():
        index_path = dist_dir / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
        raise HTTPException(status_code=404, detail=f"Frontend build not found at {index_path}.")

    @target_app.get("/favicon.ico", include_in_schema=False)
    async def serve_favicon():
        fav = dist_dir / "favicon.ico"
        if fav.exists():
            return FileResponse(fav)
        return Response(status_code=204)

    if os.environ.get("VQA_SKIP_SPA_CATCHALL") != "1":
        @target_app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            if full_path.startswith("api/") or full_path == "gradio" or full_path.startswith("gradio/"):
                raise HTTPException(status_code=404, detail="Route not found.")
            candidate = (dist_dir / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and str(candidate).startswith(str(dist_dir.resolve()))
            ):
                return FileResponse(candidate)
            index_path = dist_dir / "index.html"
            if index_path.exists():
                return FileResponse(index_path)
            raise HTTPException(status_code=404, detail="Frontend build not found.")


if os.environ.get("VQA_DEFER_SPA") != "1":
    mount_frontend_spa(app)
