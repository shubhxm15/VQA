from typing import Any, Literal
from pydantic import BaseModel, Field


AnswerMode = Literal["auto", "neural", "graph"]


class DetectedObjectOut(BaseModel):
    id: str
    label: str
    color: str
    location: list[int] = Field(..., description="[left, top, right, bottom]")
    text: str = ""


class ClassSummaryOut(BaseModel):
    label: str
    count: int
    objects: list[DetectedObjectOut]


class KnowledgeGraphOut(BaseModel):
    scene: str
    classes: dict[str, Any]
    objects_flat: list[DetectedObjectOut]


class AnalyzeResponse(BaseModel):
    session_id: str
    filename: str
    width: int
    height: int
    scene: str
    caption: str
    paragraph: str
    knowledge_graph: KnowledgeGraphOut
    image_url: str
    annotated_image_url: str
    suggested_questions: list[str]
    analysis_ms: int


class AskRequest(BaseModel):
    session_id: str
    question: str = Field(..., min_length=1, max_length=500)
    mode: AnswerMode = "auto"


class AskResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    mode_used: AnswerMode
    confidence_source: str
    neural_answer: str | None = None
    graph_answer: str | None = None
    latency_ms: int


class OneShotVQAResponse(BaseModel):
    analysis: AnalyzeResponse
    qa: AskResponse


class SampleImageOut(BaseModel):
    id: str
    title: str
    filename: str
    image_url: str
    suggested_questions: list[str]


class HealthResponse(BaseModel):
    status: str
    models_ready: bool
    models_loading: bool
    load_error: str | None = None
    neural_vqa_source: str | None = None
    device: str
    active_sessions: int
