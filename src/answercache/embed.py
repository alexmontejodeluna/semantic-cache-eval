"""Sentence vectors on a CPU (ONNX, INT8)."""

from __future__ import annotations

import numpy as np

from . import assets

ENCODERS = {
    # model file, tokenizer file, prefix for questions, prefix for passages
    "e5": ("e5-small-int8.onnx", "e5-small-tokenizer.json", "query: ", "passage: "),
    "minilm": ("minilm-int8.onnx", "minilm-tokenizer.json", "", ""),
}


def session(model: str):
    import onnxruntime as ort

    return ort.InferenceSession(str(assets.get(model)), providers=["CPUExecutionProvider"])


class Encoder:
    def __init__(self, name: str = "e5", max_tokens: int = 512):
        from tokenizers import Tokenizer

        model, tokenizer, self.question_prefix, self.passage_prefix = ENCODERS[name]
        self.session = session(model)
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(assets.get(tokenizer)))
        self.tokenizer.enable_truncation(max_tokens)
        self.tokenizer.no_padding()

    def _one(self, text: str) -> np.ndarray:
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
        vector = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0][0].mean(axis=0)
        return vector / np.linalg.norm(vector)

    # One text at a time: with INT8 models a vector changes slightly with the padding of its batch.
    def questions(self, texts) -> np.ndarray:
        return np.stack([self._one(self.question_prefix + t) for t in texts]).astype(np.float32)

    def passages(self, texts) -> np.ndarray:
        return np.stack([self._one(self.passage_prefix + t) for t in texts]).astype(np.float32)


class Entailment:
    """Probability that the second text follows from the first one, that nothing can be said, and that it contradicts it."""

    def __init__(self):
        from tokenizers import Tokenizer

        self.session = session("nli-int8.onnx")
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(assets.get("nli-tokenizer.json")))
        self.tokenizer.no_padding()

    def __call__(self, first: str, second: str) -> tuple[float, float, float]:
        code = self.tokenizer.encode(first, second)
        ids = np.array([code.ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.array([code.type_ids], dtype=np.int64)}
        logits = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0][0].astype(np.float64)
        p = np.exp(logits - logits.max())
        return tuple(float(x) for x in p / p.sum())
