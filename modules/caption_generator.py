import os
import re
from subprocess import DEVNULL, check_output

import numpy as np
from PIL import Image

PATH_TO_CAPTION_SCRIPT = "DeepRNN/main.py"

_blip_processor = None
_blip_model = None
_blip_device = None


def _load_blip():
    global _blip_processor, _blip_model, _blip_device
    if _blip_model is not None:
        return
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor

    forced_device = os.environ.get("VQA_DEVICE", "").strip().lower()
    if forced_device in {"cpu", "cuda"}:
        _blip_device = torch.device(forced_device)
    else:
        _blip_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    _blip_model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    _blip_model.to(_blip_device)
    _blip_model.eval()


def _caption_with_blip(image):
    import torch

    _load_blip()
    if isinstance(image, (str, os.PathLike)):
        pil_image = Image.open(image).convert("RGB")
    elif isinstance(image, Image.Image):
        pil_image = image.convert("RGB")
    else:
        pil_image = Image.fromarray(np.asarray(image).astype("uint8"), "RGB")

    inputs = _blip_processor(images=pil_image, return_tensors="pt")
    inputs = {key: value.to(_blip_device) for key, value in inputs.items()}
    with torch.no_grad():
        output_ids = _blip_model.generate(**inputs, max_new_tokens=30)
    caption = _blip_processor.decode(output_ids[0], skip_special_tokens=True)
    caption = caption.strip()
    if caption and not caption.endswith("."):
        caption += "."
    return caption


def generate_caption(filename):
    """
    Caption an image frame using a neural captioner (BLIP).
    Falls back to the legacy DeepRNN script only when explicitly enabled.
    """
    try:
        return _caption_with_blip(filename)
    except Exception:
        pass

    if os.environ.get("VQA_USE_DEEPRNN") == "1":
        try:
            out = check_output(
                ["python", PATH_TO_CAPTION_SCRIPT, "--test_image", filename],
                stderr=DEVNULL,
            )
            caption = re.findall(r"\*\*([A-Z a-z \.\,]+)\*\*", bytes.decode(out, "utf-8"))
            if caption:
                return caption[0]
        except Exception:
            pass
    return ""
