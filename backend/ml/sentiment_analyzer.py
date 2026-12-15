"""Layer 3: Sentiment Analysis Module (Positive / Neutral / Negative + Polarity Score)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.config import EMOTION_POLARITY, SENTIMENT_LABELS, settings
from backend.ml.emotion_classifier import EmotionPrediction
from backend.nlp.preprocessor import PreprocessedText, preprocess_text

_POSITIVE_CUES: frozenset[str] = frozenset(
    {
        "happy", "grateful", "thankful", "excited", "proud", "calm", "peaceful",
        "hopeful", "optimistic", "good", "great", "better", "wonderful", "amazing",
        "relieved", "love", "loved", "joy", "joyful", "smile", "content", "energized",
    }
)

_NEGATIVE_CUES: frozenset[str] = frozenset(
    {
        "sad", "angry", "furious", "anxious", "stressed", "overwhelmed", "afraid",
        "scared", "terrified", "lonely", "hopeless", "worthless", "exhausted",
        "drained", "burnt", "burnout", "depressed", "miserable", "hurt", "pain",
        "hate", "worried", "panic", "nervous", "empty", "tired", "crying", "bad",
    }
)

_HF_SENTIMENT_MAP: dict[str, str] = {
    "positive": "Positive",
    "pos": "Positive",
    "label_2": "Positive",
    "neutral": "Neutral",
    "neu": "Neutral",
    "label_1": "Neutral",
    "negative": "Negative",
    "neg": "Negative",
    "label_0": "Negative",
}


@dataclass(frozen=True)
class SentimentPrediction:
    """Sentiment polarity classification and numeric wellness polarity (-1.0 to +1.0)."""

    sentiment: str
    confidence: float
    scores: dict[str, float]
    polarity_score: float
    model_used: str

    def to_dict(self) -> dict[str, object]:
        return {
            "sentiment": self.sentiment,
            "confidence": round(self.confidence, 4),
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
            "polarity_score": round(self.polarity_score, 4),
            "model_used": self.model_used,
        }


class SentimentAnalyzer:
    """Sentiment analysis combining Transformer polarity (when available) and emotional alignment."""

    def __init__(self) -> None:
        self._hf_pipeline: Any = None
        self._initialized = False
        self._backend = "emotion-aligned-sentiment"

    def _ensure_loaded(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        wants_hf = settings.enable_hf_download or settings.model_backend in ("transformer", "hf")
        if not wants_hf:
            return
        try:
            from transformers import pipeline

            self._hf_pipeline = pipeline(
                "text-classification",
                model=settings.hf_sentiment_model,
                top_k=None,
                truncation=True,
                local_files_only=not settings.enable_hf_download,
            )
            self._backend = f"transformer:{settings.hf_sentiment_model}"
        except Exception:
            self._hf_pipeline = None

    def analyze(
        self,
        text: str,
        emotion_pred: EmotionPrediction,
        preprocessed: PreprocessedText | None = None,
    ) -> SentimentPrediction:
        """Classify message into Positive, Neutral, or Negative with continuous polarity score."""
        self._ensure_loaded()
        prep = preprocessed or preprocess_text(text)

        # Derive sentiment probabilities from emotion distribution
        pos_from_emo = emotion_pred.scores.get("Happy", 0.0)
        neu_from_emo = emotion_pred.scores.get("Neutral", 0.0)
        neg_from_emo = sum(
            emotion_pred.scores.get(e, 0.0) for e in ("Sad", "Angry", "Anxiety", "Fear", "Stress")
        )

        # Lexical polarity boost with negation awareness
        pos_hits = 0.0
        neg_hits = 0.0
        neg_win = 0
        for tok in prep.tokens:
            if tok in {"not", "no", "never", "cannot", "hardly", "barely"}:
                neg_win = 3
                continue
            if tok in _POSITIVE_CUES:
                if neg_win > 0:
                    neg_hits += 1.0
                else:
                    pos_hits += 1.0
            elif tok in _NEGATIVE_CUES:
                if neg_win > 0:
                    pos_hits += 0.4
                else:
                    neg_hits += 1.0
            if neg_win > 0:
                neg_win -= 1

        lex_total = pos_hits + neg_hits
        if lex_total > 0:
            lex_pos = pos_hits / lex_total
            lex_neg = neg_hits / lex_total
            lex_neu = 0.1
        else:
            lex_pos, lex_neu, lex_neg = 0.15, 0.70, 0.15

        scores = {
            "Positive": 0.75 * pos_from_emo + 0.25 * lex_pos,
            "Neutral": 0.75 * neu_from_emo + 0.25 * lex_neu,
            "Negative": 0.75 * neg_from_emo + 0.25 * lex_neg,
        }

        if self._hf_pipeline is not None:
            try:
                out = self._hf_pipeline(prep.original_text or prep.cleaned_text)
                items = out[0] if isinstance(out, list) and out and isinstance(out[0], list) else out
                hf_scores = {label: 0.0 for label in SENTIMENT_LABELS}
                for item in items:
                    mapped = _HF_SENTIMENT_MAP.get(str(item["label"]).lower(), "Neutral")
                    hf_scores[mapped] += float(item["score"])
                scores = {
                    k: 0.65 * hf_scores[k] + 0.35 * scores[k] for k in SENTIMENT_LABELS
                }
            except Exception:
                pass

        total = sum(scores.values()) or 1.0
        scores = {k: scores[k] / total for k in SENTIMENT_LABELS}
        best = max(scores, key=scores.get)  # type: ignore[arg-type]

        polarity = sum(
            emotion_pred.scores.get(emo, 0.0) * weight for emo, weight in EMOTION_POLARITY.items()
        )
        polarity = max(-1.0, min(1.0, polarity))

        return SentimentPrediction(
            sentiment=best,
            confidence=scores[best],
            scores=scores,
            polarity_score=polarity,
            model_used=self._backend,
        )
