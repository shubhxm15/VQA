import os
import re

from utils.nostderrout import nostderrout

_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "this", "that", "these",
    "those", "in", "on", "at", "to", "of", "for", "and", "or", "what", "which",
    "who", "where", "when", "how", "many", "much", "does", "do", "did", "image",
    "picture", "photo", "there",
}


class AnswerGenerator:
    def __init__(self, verbose=False):
        """
        Prefer neural VQA (BLIP, optionally fine-tuned with backprop).
        Keep paragraph fallback for structured knowledge-graph questions.
        """
        self.verbose = verbose
        self.model = None
        self.neural_vqa = None

        if verbose:
            print("Loading model. This might take a while...")

        try:
            from modules.vqa_model import NeuralVQA

            self.neural_vqa = NeuralVQA.get(verbose=verbose)
        except Exception as exc:
            self.neural_vqa = None
            if verbose:
                print(f"Neural VQA unavailable: {exc}")

        if os.environ.get("VQA_USE_DEEPPAVLOV") == "1":
            try:
                from deeppavlov import build_model, configs

                config = getattr(configs.squad, "squad", None) or getattr(
                    configs.squad, "squad_bert", None
                )
                with nostderrout():
                    self.model = build_model(config, download=True)
            except Exception:
                self.model = None

        if verbose:
            if self.neural_vqa is not None:
                print(f"Loaded neural VQA ({self.neural_vqa.source} weights).")
            elif self.model is not None:
                print("Loaded DeepPavlov model.")
            else:
                print("Loaded fallback question answering.")

    def predict(self, comprehension, question, image=None):
        """
        Predict an answer. When an image is provided, neural VQA is used first.
        """
        neural_answer = None
        if self.neural_vqa is not None and image is not None:
            try:
                neural_answer = self.neural_vqa.predict(image, question)
            except Exception:
                neural_answer = None

        graph_answer = None
        if self.model is not None:
            try:
                graph_answer = self.model([comprehension], [question])[0]
            except Exception:
                graph_answer = None
        if not graph_answer:
            graph_answer = self._fallback_answer(comprehension, question)

        answer = self._fuse(question, neural_answer, graph_answer, comprehension)
        return [answer]

    @staticmethod
    def _fuse(question, neural_answer, graph_answer, comprehension):
        del question, comprehension
        neural = (neural_answer or "").strip()
        graph = (graph_answer or "").strip()

        # The fine-tuned BLIP model sees the pixels directly, so it is the
        # default answer. The knowledge-graph sentence is only a backup.
        if neural:
            return neural
        return graph

    @staticmethod
    def _fallback_answer(comprehension, question):
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", comprehension) if s.strip()]
        if not sentences:
            return ""

        q_words = set(re.findall(r"[a-z0-9]+", question.lower())) - _STOP
        q_lower = question.lower()

        def score(sentence):
            words = set(re.findall(r"[a-z0-9]+", sentence.lower()))
            overlap = len(q_words & words)
            bonus = 0
            if "color" in q_lower or "wearing" in q_lower:
                bonus += 2 if "color" in sentence.lower() or "wearing" in sentence.lower() else 0
            if "how many" in q_lower or "count" in q_lower:
                bonus += 2 if any(
                    w in sentence.lower() for w in ("one", "two", "three", "four", "five", "there")
                ) else 0
            if "where" in q_lower:
                bonus += 2 if "taken" in sentence.lower() or "this is" in sentence.lower() else 0
            return overlap + bonus

        ranked = sorted(sentences, key=score, reverse=True)
        best = ranked[0]
        if "how many" in q_lower:
            match = re.search(
                r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b",
                best.lower(),
            )
            if match:
                return match.group(1)
        if "where" in q_lower:
            match = re.search(r"taken at (?:a |an )?(.+?)\.", best, flags=re.I)
            if match:
                return match.group(1)
            match = re.search(r"This is (?:a |an )?(.+?)\.", best, flags=re.I)
            if match:
                return match.group(1)
        if "color" in q_lower:
            match = re.search(r"wearing (\w+) color", best, flags=re.I)
            if match:
                return match.group(1)
            match = re.search(r"is (\w+) in color", best, flags=re.I)
            if match:
                return match.group(1)
        return best
