import os
from pathlib import Path

import torch
from PIL import Image


DEFAULT_MODEL_ID = "Salesforce/blip-vqa-base"
FINETUNED_DIR = Path("./data/finetuned_vqa")


class NeuralVQA:
    """
    BLIP visual question answering.
    Prefers locally fine-tuned weights (updated with backpropagation) when present.
    """

    _instance = None

    def __init__(self, verbose=False):
        self.verbose = verbose
        forced_device = os.environ.get("VQA_DEVICE", "").strip().lower()
        if forced_device in {"cpu", "cuda"}:
            self.device = torch.device(forced_device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None
        self.source = None
        self._load()

    @classmethod
    def get(cls, verbose=False):
        if cls._instance is None:
            cls._instance = cls(verbose=verbose)
        return cls._instance

    def _load(self):
        from transformers import BlipForQuestionAnswering, BlipProcessor

        custom_model_id = os.environ.get("VQA_MODEL_ID", "").strip()
        if FINETUNED_DIR.exists() and (FINETUNED_DIR / "config.json").exists():
            model_path = str(FINETUNED_DIR)
            self.source = "finetuned"
        elif custom_model_id:
            model_path = custom_model_id
            self.source = "finetuned-hub"
        else:
            model_path = DEFAULT_MODEL_ID
            self.source = "pretrained"

        if self.verbose:
            print(f"Loading neural VQA weights from {model_path} ({self.source})...")

        self.processor = BlipProcessor.from_pretrained(model_path)
        self.model = BlipForQuestionAnswering.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        if self.verbose:
            print("Neural VQA ready.")

    def predict(self, image, question):
        """
        :param image: RGB numpy array or PIL Image or filesystem path
        :param question: natural language question
        :return: answer string
        """
        if isinstance(image, (str, Path)):
            pil_image = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            pil_image = image.convert("RGB")
        else:
            pil_image = Image.fromarray(image.astype("uint8"), "RGB")

        inputs = self.processor(images=pil_image, text=question, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=20)
        answer = self.processor.decode(output_ids[0], skip_special_tokens=True)
        return answer.strip()
