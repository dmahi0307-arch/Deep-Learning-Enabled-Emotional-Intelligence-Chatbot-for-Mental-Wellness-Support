"""Layer 2: Word & Sentence Embedding + Semantic Context Similarity Engine."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

from backend.nlp.preprocessor import PreprocessedText, preprocess_text


@dataclass(frozen=True)
class SentenceEmbeddingResult:
    """Normalized sentence representation and semantic similarity to prior turn."""

    vector: list[float]
    dimension: int
    norm: float
    backend: str
    context_similarity: float | None = None

    def to_summary(self) -> dict[str, object]:
        return {
            "dimension": self.dimension,
            "norm": round(self.norm, 4),
            "backend": self.backend,
            "context_similarity": (
                round(self.context_similarity, 4) if self.context_similarity is not None else None
            ),
            "preview": [round(v, 4) for v in self.vector[:6]],
        }


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length embedding vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _l2_normalize(vec: list[float]) -> tuple[list[float], float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec, 0.0
    return [v / norm for v in vec], norm


class SentenceEmbedder:
    """Generates contextual sentence embeddings using active neural encoders or token hashing."""

    FALLBACK_DIM = 128

    def _hashed_token_embedding(self, tokens: list[str]) -> list[float]:
        vec = [0.0] * self.FALLBACK_DIM
        if not tokens:
            return vec
        # Unigrams + bigrams for order/negation sensitivity
        ngrams = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for gram in ngrams:
            digest = hashlib.sha256(gram.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.FALLBACK_DIM
            sign = 1.0 if (digest[2] & 1) == 0 else -1.0
            weight = 1.35 if "_" in gram else 1.0
            vec[idx] += sign * weight
        normed, _ = _l2_normalize(vec)
        return normed

    def _encode_neural_vector(
        self, neural_bundle: dict[str, Any], prep: PreprocessedText
    ) -> tuple[list[float], float]:
        import torch

        model = neural_bundle["model"]
        vocab = neural_bundle["vocab"]
        max_len = int(neural_bundle.get("max_len", 64))
        ids = vocab.encode(prep.tokens, max_len=max_len)
        tensor = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            raw_vec = (
                model.encode_sequence(tensor)[0].tolist()
                if hasattr(model, "encode_sequence")
                else model(tensor)[0].tolist()
            )
        return _l2_normalize([float(x) for x in raw_vec])

    def embed(
        self,
        text: str,
        preprocessed: PreprocessedText | None = None,
        neural_bundle: dict[str, Any] | None = None,
        backend_label: str = "contextual-hybrid",
        previous_text: str | None = None,
    ) -> SentenceEmbeddingResult:
        """Compute sentence embedding and optional semantic similarity to prior user turn."""
        prep = preprocessed or preprocess_text(text)

        if neural_bundle is not None and "model" in neural_bundle and "vocab" in neural_bundle:
            vec, norm = self._encode_neural_vector(neural_bundle, prep)
            sim = None
            if previous_text:
                prev_vec, _ = self._encode_neural_vector(
                    neural_bundle, preprocess_text(previous_text)
                )
                sim = cosine_similarity(vec, prev_vec)
            return SentenceEmbeddingResult(
                vector=vec,
                dimension=len(vec),
                norm=norm,
                backend=backend_label,
                context_similarity=sim,
            )

        vec = self._hashed_token_embedding(prep.filtered_tokens or prep.tokens)
        sim = None
        if previous_text:
            prev_prep = preprocess_text(previous_text)
            prev_vec = self._hashed_token_embedding(prev_prep.filtered_tokens or prev_prep.tokens)
            sim = cosine_similarity(vec, prev_vec)
        return SentenceEmbeddingResult(
            vector=vec,
            dimension=len(vec),
            norm=1.0 if any(vec) else 0.0,
            backend="hashed-ngram-embedding",
            context_similarity=sim,
        )
