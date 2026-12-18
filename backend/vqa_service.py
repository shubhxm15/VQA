from __future__ import annotations

import io
import os
import sys
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from backend.config import PROJECT_ROOT, SAMPLES_DIR, settings
from backend.schemas import (
    AnalyzeResponse,
    AnswerMode,
    AskResponse,
    DetectedObjectOut,
    HealthResponse,
    KnowledgeGraphOut,
    SampleImageOut,
)

# Ensure project root is importable for lazy module imports.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


SAMPLE_CATALOG: dict[str, dict[str, Any]] = {
    "picnic": {
        "title": "Park Picnic",
        "filename": "picnic.jpg",
        "questions": [
            "How many people are there?",
            "Where is this image taken?",
            "What color is the ball?",
            "What are the people doing?",
        ],
    },
    "elephant": {
        "title": "Elephant Corral",
        "filename": "elephant.jpg",
        "questions": [
            "Where is this image taken?",
            "What animal is in the image?",
            "What color is the elephant?",
            "How many elephants are there?",
        ],
    },
    "tennis": {
        "title": "Tennis Court",
        "filename": "tennis.jpg",
        "questions": [
            "What color is the person wearing?",
            "What is the person holding?",
            "What sport is this?",
            "Where is this image taken?",
        ],
    },
    "frisbee": {
        "title": "Frisbee Throw",
        "filename": "frisbee.jpg",
        "questions": [
            "What is the man doing?",
            "What color is the frisbee?",
            "What is in the air?",
            "What color is the person wearing?",
        ],
    },
}


@dataclass
class ImageSession:
    session_id: str
    filename: str
    width: int
    height: int
    image_rgb: Any
    original_jpeg: bytes
    annotated_jpeg: bytes
    scene: str
    caption: str
    paragraph: str
    knowledge_graph: KnowledgeGraphOut
    suggested_questions: list[str]
    analysis_ms: int


def _encode_jpeg(rgb_array: Any, quality: int = 90) -> bytes:
    pil_img = Image.fromarray(rgb_array.astype("uint8"), "RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _serialize_knowledge(raw_knowledge: dict[str, Any]) -> tuple[KnowledgeGraphOut, list[DetectedObjectOut]]:
    scene = str(raw_knowledge.get("scene", "unknown"))
    classes_out: dict[str, Any] = {}
    objects_flat: list[DetectedObjectOut] = []

    for label, info in raw_knowledge.get("classes", {}).items():
        label_str = str(label)
        count_val = int(info.get("count", 0))
        objs_out: dict[str, Any] = {}
        for obj_id, props in info.get("objects", {}).items():
            loc = [int(v) for v in props.get("location", [0, 0, 0, 0])]
            color = str(props.get("color", "unknown"))
            text = str(props.get("text", "") or "")
            obj_payload = {
                "color": color,
                "location": loc,
                "text": text,
            }
            objs_out[str(obj_id)] = obj_payload
            objects_flat.append(
                DetectedObjectOut(
                    id=str(obj_id),
                    label=label_str,
                    color=color,
                    location=loc,
                    text=text,
                )
            )
        classes_out[label_str] = {"count": count_val, "objects": objs_out}

    return KnowledgeGraphOut(
        scene=scene,
        classes=classes_out,
        objects_flat=objects_flat,
    ), objects_flat


def _build_suggested_questions(
    filename: str,
    scene: str,
    objects_flat: list[DetectedObjectOut],
    classes: dict[str, Any],
) -> list[str]:
    stem = Path(filename).stem.lower()
    if stem in SAMPLE_CATALOG:
        return list(SAMPLE_CATALOG[stem]["questions"])

    questions: list[str] = []
    if classes:
        top_label = next(iter(classes.keys()))
        questions.append(
            f"How many {top_label}s are there?"
            if not top_label.endswith("s")
            else f"How many {top_label} are there?"
        )
        if top_label == "person":
            questions.append("What color is the person wearing?")
        else:
            questions.append(f"What color is the {top_label}?")

    questions.append("Where is this image taken?")
    questions.append("What is happening in this image?")

    if any(obj.text for obj in objects_flat):
        questions.append("What text is written in the image?")

    deduped: list[str] = []
    for q in questions:
        if q not in deduped:
            deduped.append(q)
    return deduped[:4]


class VQAService:
    """Thread-safe VQA pipeline orchestrator with lazy ML initialization."""

    def __init__(self) -> None:
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._sessions_lock = threading.Lock()
        self._sessions: OrderedDict[str, ImageSession] = OrderedDict()

        self._answer_generator: Any = None
        self._paragraph_generator: Any = None
        self._knowledge_graph_mod: Any = None
        self._generate_caption_fn: Any = None
        self._device_name: str = "cpu"
        self._models_loading = False
        self._models_ready = False
        self._load_error: str | None = None

    def ensure_models_loaded(self) -> None:
        if self._models_ready:
            return
        with self._load_lock:
            if self._models_ready:
                return
            self._models_loading = True
            self._load_error = None
            try:
                os.chdir(PROJECT_ROOT)
                import torch
                import knowledge_graph
                from modules.answer_generator import AnswerGenerator
                from modules.caption_generator import generate_caption
                from modules.paragraph_generator import ParagraphGenerator

                forced_device = os.environ.get("VQA_DEVICE", "").strip().lower()
                if forced_device in {"cpu", "cuda"}:
                    self._device_name = forced_device
                else:
                    self._device_name = "cuda" if torch.cuda.is_available() else "cpu"
                self._knowledge_graph_mod = knowledge_graph
                self._generate_caption_fn = generate_caption
                self._paragraph_generator = ParagraphGenerator()
                self._answer_generator = AnswerGenerator(verbose=True)
                self._models_ready = True
            except Exception as exc:
                self._load_error = str(exc)
                raise
            finally:
                self._models_loading = False

    def warmup_async(self) -> None:
        if self._models_ready or self._models_loading:
            return
        thread = threading.Thread(target=self._safe_warmup, daemon=True, name="vqa-warmup")
        thread.start()

    def _safe_warmup(self) -> None:
        try:
            self.ensure_models_loaded()
        except Exception:
            pass

    def health(self) -> HealthResponse:
        neural_source = None
        if self._answer_generator and self._answer_generator.neural_vqa is not None:
            neural_source = self._answer_generator.neural_vqa.source

        with self._sessions_lock:
            session_count = len(self._sessions)

        return HealthResponse(
            status="ok",
            models_ready=self._models_ready,
            models_loading=self._models_loading,
            load_error=self._load_error,
            neural_vqa_source=neural_source,
            device=self._device_name,
            active_sessions=session_count,
        )

    def list_samples(self) -> list[SampleImageOut]:
        items: list[SampleImageOut] = []
        for sample_id, meta in SAMPLE_CATALOG.items():
            path = SAMPLES_DIR / meta["filename"]
            if path.exists():
                items.append(
                    SampleImageOut(
                        id=sample_id,
                        title=meta["title"],
                        filename=meta["filename"],
                        image_url=f"/api/samples/{sample_id}/image",
                        suggested_questions=meta["questions"],
                    )
                )
        return items

    def get_sample_path(self, sample_id: str) -> Path | None:
        meta = SAMPLE_CATALOG.get(sample_id)
        if not meta:
            return None
        path = SAMPLES_DIR / meta["filename"]
        return path if path.exists() else None

    def analyze_image(self, image_bytes: bytes, filename: str = "upload.jpg") -> AnalyzeResponse:
        self.ensure_models_loaded()
        import numpy as np

        try:
            pil_image = Image.open(io.BytesIO(image_bytes))
            pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
        except Exception as exc:
            raise ValueError(f"Invalid image file: {exc}") from exc

        width, height = pil_image.size
        max_side = 1400
        if max(width, height) > max_side:
            scale = max_side / float(max(width, height))
            pil_image = pil_image.resize(
                (max(1, int(width * scale)), max(1, int(height * scale))),
                Image.Resampling.LANCZOS,
            )
            width, height = pil_image.size

        image_rgb = np.asarray(pil_image, dtype=np.uint8)
        original_jpeg = _encode_jpeg(image_rgb, quality=92)

        t0 = time.perf_counter()
        with self._infer_lock:
            os.chdir(PROJECT_ROOT)
            caption = self._generate_caption_fn(pil_image)
            raw_knowledge, annotated_rgb = self._knowledge_graph_mod.create_knowledge_graph(
                image_rgb.copy()
            )
            paragraph = self._paragraph_generator.generate(raw_knowledge)
            if caption:
                paragraph = (paragraph + " " + caption).strip()
        analysis_ms = int((time.perf_counter() - t0) * 1000)

        annotated_jpeg = _encode_jpeg(annotated_rgb, quality=90)
        kg_out, objects_flat = _serialize_knowledge(raw_knowledge)
        suggested = _build_suggested_questions(filename, kg_out.scene, objects_flat, kg_out.classes)

        session_id = uuid.uuid4().hex[:12]
        session = ImageSession(
            session_id=session_id,
            filename=filename,
            width=width,
            height=height,
            image_rgb=image_rgb,
            original_jpeg=original_jpeg,
            annotated_jpeg=annotated_jpeg,
            scene=kg_out.scene,
            caption=caption or "",
            paragraph=paragraph,
            knowledge_graph=kg_out,
            suggested_questions=suggested,
            analysis_ms=analysis_ms,
        )

        with self._sessions_lock:
            self._sessions[session_id] = session
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > settings.MAX_SESSIONS:
                self._sessions.popitem(last=False)

        return self._to_analyze_response(session)

    def _to_analyze_response(self, session: ImageSession) -> AnalyzeResponse:
        return AnalyzeResponse(
            session_id=session.session_id,
            filename=session.filename,
            width=session.width,
            height=session.height,
            scene=session.scene,
            caption=session.caption,
            paragraph=session.paragraph,
            knowledge_graph=session.knowledge_graph,
            image_url=f"/api/sessions/{session.session_id}/image",
            annotated_image_url=f"/api/sessions/{session.session_id}/annotated",
            suggested_questions=session.suggested_questions,
            analysis_ms=session.analysis_ms,
        )

    def get_session(self, session_id: str) -> ImageSession | None:
        with self._sessions_lock:
            session = self._sessions.get(session_id)
            if session is not None:
                self._sessions.move_to_end(session_id)
            return session

    def get_session_summary(self, session_id: str) -> AnalyzeResponse | None:
        session = self.get_session(session_id)
        return self._to_analyze_response(session) if session else None

    def answer_question(
        self,
        session_id: str,
        question: str,
        mode: AnswerMode = "auto",
    ) -> AskResponse:
        session = self.get_session(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found or expired.")

        self.ensure_models_loaded()
        assert self._answer_generator is not None

        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Question cannot be empty.")

        t0 = time.perf_counter()
        with self._infer_lock:
            os.chdir(PROJECT_ROOT)
            ag = self._answer_generator

            neural_answer: str | None = None
            if ag.neural_vqa is not None and mode in {"auto", "neural"}:
                try:
                    neural_answer = ag.neural_vqa.predict(session.image_rgb, clean_question)
                except Exception:
                    neural_answer = None

            graph_answer: str | None = None
            if mode in {"auto", "graph"}:
                if ag.model is not None:
                    try:
                        graph_answer = ag.model([session.paragraph], [clean_question])[0]
                    except Exception:
                        graph_answer = None
                if not graph_answer:
                    graph_answer = ag._fallback_answer(session.paragraph, clean_question)

            if mode == "neural":
                final_answer = (neural_answer or "").strip() or (
                    ag._fallback_answer(session.paragraph, clean_question)
                )
                source = "Neural BLIP-VQA" if neural_answer else "Knowledge Graph Fallback"
            elif mode == "graph":
                final_answer = (graph_answer or "").strip() or "I could not find that in the knowledge graph."
                source = "DeepPavlov SQuAD" if ag.model is not None else "Knowledge Graph"
            else:
                final_answer = ag._fuse(
                    clean_question,
                    neural_answer,
                    graph_answer,
                    session.paragraph,
                )
                if final_answer and neural_answer and final_answer == neural_answer.strip():
                    if graph_answer and final_answer == graph_answer.strip():
                        source = "Neural VQA + Knowledge Graph"
                    else:
                        source = "Neural BLIP-VQA"
                elif final_answer and graph_answer and final_answer == graph_answer.strip():
                    source = "Knowledge Graph"
                else:
                    source = "Auto Fusion"

        latency_ms = int((time.perf_counter() - t0) * 1000)

        return AskResponse(
            session_id=session_id,
            question=clean_question,
            answer=final_answer or "Unable to determine an answer.",
            mode_used=mode,
            confidence_source=source,
            neural_answer=(neural_answer or "").strip() or None,
            graph_answer=(graph_answer or "").strip() or None,
            latency_ms=latency_ms,
        )


vqa_service = VQAService()
