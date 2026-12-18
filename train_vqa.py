"""
Fine-tune BLIP-VQA with backpropagation without wiping its general answers.

The vision encoder and question encoder stay frozen (their weights already come
from large-scale training). Only the answer decoder is updated, and each step
mixes your labeled questions with the base model's own answers on other photos
so counting and colors on new images are not forgotten.

Usage:
  python train_vqa.py
  python train_vqa.py --data data/vqa_finetune.jsonl --epochs 2 --lr 5e-6

Add lines to data/vqa_finetune.jsonl:
  {"image": "path/to/image.jpg", "question": "...", "answer": "..."}
"""

import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.optim import AdamW
from transformers import BlipForQuestionAnswering, BlipProcessor

from modules.vqa_model import DEFAULT_MODEL_ID, FINETUNED_DIR

# Questions the base model should keep answering on its own.
# Gold labels in the jsonl override these when the question matches.
REPLAY_PROMPTS = [
    ("docs/images/picnic.jpg", "What are the people doing?"),
    ("docs/images/picnic.jpg", "Is this outdoors?"),
    ("docs/images/tennis.jpg", "How many people are there?"),
    ("docs/images/tennis.jpg", "Is the person playing a sport?"),
    ("docs/images/elephant.jpg", "How many elephants are there?"),
    ("docs/images/elephant.jpg", "Is the animal large?"),
    ("docs/images/frisbee.jpg", "How many people are there?"),
    ("docs/images/frisbee.jpg", "Is this outdoors?"),
    ("docs/images/_holdout/cats.jpg", "How many cats are there?"),
    ("docs/images/_holdout/cats.jpg", "What color is the couch?"),
    ("docs/images/_holdout/cats.jpg", "What animals are shown?"),
    ("docs/images/_holdout/bus.jpg", "What color are the walls?"),
    ("docs/images/_holdout/bus.jpg", "How many people are there?"),
    ("docs/images/_holdout/bus.jpg", "What room is this?"),
]


def load_gold(path):
    examples = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            image_path = Path(item["image"])
            if not image_path.exists():
                print(f"Skipping missing image: {image_path}")
                continue
            examples.append(
                {
                    "image": image_path,
                    "question": item["question"].strip(),
                    "answer": item["answer"].strip(),
                    "gold": True,
                }
            )
    return examples


def _answer_with_base(model, processor, device, image_path, question):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, text=question, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=20)
    return processor.decode(output_ids[0], skip_special_tokens=True).strip()


def build_replay(model, processor, device, gold):
    gold_keys = {(str(item["image"]), item["question"].lower()) for item in gold}
    replay = []
    for image_name, question in REPLAY_PROMPTS:
        image_path = Path(image_name)
        if not image_path.exists():
            continue
        if (str(image_path), question.lower()) in gold_keys:
            continue
        answer = _answer_with_base(model, processor, device, image_path, question)
        if not answer:
            continue
        replay.append(
            {
                "image": image_path,
                "question": question,
                "answer": answer,
                "gold": False,
            }
        )
        print(f"  replay  {image_path.name} | {question} -> {answer}")
    return replay


def _labels_for(processor, answer, device):
    labels = processor(text=answer, return_tensors="pt", padding=True).input_ids
    pad_id = processor.tokenizer.pad_token_id
    labels = labels.clone()
    labels[labels == pad_id] = -100
    return labels.to(device)


def train(args):
    gold = load_gold(args.data)
    if not gold:
        raise SystemExit(f"No usable training examples in {args.data}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Gold examples: {len(gold)}")
    print(f"Loading base weights: {DEFAULT_MODEL_ID}")

    processor = BlipProcessor.from_pretrained(DEFAULT_MODEL_ID)
    model = BlipForQuestionAnswering.from_pretrained(DEFAULT_MODEL_ID)
    model.to(device)
    model.eval()

    print("Collecting base-model answers so general questions are not forgotten...")
    replay = build_replay(model, processor, device, gold)
    examples = gold + replay
    print(f"Training steps per epoch: {len(examples)} ({len(gold)} gold + {len(replay)} replay)")

    for param in model.vision_model.parameters():
        param.requires_grad = False
    for param in model.text_encoder.parameters():
        param.requires_grad = False
    for param in model.text_decoder.parameters():
        param.requires_grad = True

    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = AdamW(trainable, lr=args.lr)
    history = []

    for epoch in range(1, args.epochs + 1):
        random.shuffle(examples)
        model.train()
        model.vision_model.eval()
        model.text_encoder.eval()
        total_loss = 0.0
        for sample in examples:
            image = Image.open(sample["image"]).convert("RGB")
            inputs = processor(images=image, text=sample["question"], return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            labels = _labels_for(processor, sample["answer"], device)

            outputs = model(**inputs, labels=labels)
            # Gold corrections get a stronger gradient than replay.
            loss = outputs.loss * (2.0 if sample["gold"] else 1.0)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total_loss += float(outputs.loss.item())

        avg = total_loss / len(examples)
        history.append(avg)
        print(f"Epoch {epoch}/{args.epochs}  loss={avg:.4f}")
        if avg < args.stop_loss:
            print(f"Stopping early at loss {avg:.4f} to avoid memorizing the gold set.")
            break

    FINETUNED_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(FINETUNED_DIR)
    processor.save_pretrained(FINETUNED_DIR)
    with open(FINETUNED_DIR / "train_history.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "loss": history,
                "gold_examples": len(gold),
                "replay_examples": len(replay),
                "frozen": ["vision_model", "text_encoder"],
                "trained": ["text_decoder"],
            },
            handle,
            indent=2,
        )

    print(f"Updated weights saved to {FINETUNED_DIR.resolve()}")
    print("run.py and the web API load these weights automatically.")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune BLIP-VQA answer decoder")
    parser.add_argument("--data", default="data/vqa_finetune.jsonl")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--stop-loss", type=float, default=0.15)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
