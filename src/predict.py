"""Eğitilmiş modelle tahmin."""

from __future__ import annotations

import os
from functools import lru_cache

from transformers import pipeline

from .preprocess import clean_text

MODEL_ID = os.getenv("MODEL_ID", "models/berturk-duygu")


@lru_cache(maxsize=1)
def get_classifier():
    return pipeline("text-classification", model=MODEL_ID, tokenizer=MODEL_ID, top_k=None, truncation=True)


def predict(texts: list[str] | str) -> list[dict[str, float]]:
    if isinstance(texts, str):
        texts = [texts]
    outputs = get_classifier()([clean_text(t) for t in texts])
    return [{o["label"]: float(o["score"]) for o in out} for out in outputs]


if __name__ == "__main__":
    import sys

    for text, scores in zip(sys.argv[1:], predict(sys.argv[1:])):
        label = max(scores, key=scores.get)
        print(f"{label:8s} {scores[label]:.3f}  {text}")
