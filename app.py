"""Hugging Face Spaces entrypoint: ZeroGPU-compatible Gradio + FastAPI + React UI."""

import inspect
import io
import os

# Disable Gradio SSR before importing gradio so its Node SSR server does not bind port 7860
# before uvicorn starts.
os.environ["GRADIO_SSR_MODE"] = "false"

# Import spaces before torch/transformers so ZeroGPU detects @spaces.GPU at startup.
try:
    import spaces
except ImportError:
    class _SpacesFallback:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            return fn if fn is not None else (lambda f: f)

    spaces = _SpacesFallback()

os.environ.setdefault("HF_HOME", "/tmp/huggingface")
os.environ.setdefault("TORCH_HOME", "/tmp/torch")
os.environ.setdefault("VQA_CORS_ORIGINS", "*")
os.environ.setdefault("VQA_PRELOAD_MODELS", "1")
os.environ.setdefault("VQA_DEVICE", "cpu")
os.environ.setdefault("VQA_SKIP_SPA_CATCHALL", "1")

import gradio as gr
import uvicorn

from backend.main import app as fastapi_app
from backend.vqa_service import vqa_service


@spaces.GPU(duration=60)
def gradio_vqa(image, question: str) -> str:
    if image is None:
        return "Please upload an image first."
    if not question or not question.strip():
        return "Please enter a question."
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=92)
    analysis = vqa_service.analyze_image(buf.getvalue(), "gradio_upload.jpg")
    result = vqa_service.answer_question(analysis.session_id, question.strip(), mode="auto")
    return result.answer


with gr.Blocks(title="Visual Question Answering") as demo:
    gr.Markdown(
        "## Visual Question Answering\n"
        "Ask questions about any uploaded image (or open `/` for the full React UI)."
    )
    with gr.Row():
        img_in = gr.Image(type="pil", label="Upload Image")
        with gr.Column():
            q_in = gr.Textbox(label="Question", placeholder="What is happening in this image?")
            ask_btn = gr.Button("Ask", variant="primary")
            ans_out = gr.Textbox(label="Answer", interactive=False)
    ask_btn.click(fn=gradio_vqa, inputs=[img_in, q_in], outputs=ans_out)

# React SPA routes (/, /assets, /fonts) are registered on fastapi_app above; mount Gradio at /gradio.
mount_kwargs = {"path": "/gradio"}
if "ssr_mode" in inspect.signature(gr.mount_gradio_app).parameters:
    mount_kwargs["ssr_mode"] = False
app = gr.mount_gradio_app(fastapi_app, demo, **mount_kwargs)


if __name__ == "__main__":
    port = int(
        os.environ.get("GRADIO_SERVER_PORT")
        or os.environ.get("PORT")
        or "7860"
    )
    uvicorn.run(app, host="0.0.0.0", port=port)
