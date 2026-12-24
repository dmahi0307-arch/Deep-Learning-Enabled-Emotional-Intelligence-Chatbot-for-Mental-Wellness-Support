"""Layer 3: Deep Learning Emotion Detection Module (Transformer / Bi-LSTM / Contextual Fallback)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.config import EMOTION_LABELS, settings
from backend.nlp.preprocessor import PreprocessedText, preprocess_text
from ml.label_mapping import HF_LABEL_TO_TARGET

# Domain-rich contextual lexicon for zero-dependency fallback & negation calibration
_EMOTION_LEXICON: dict[str, dict[str, float]] = {
    "Happy": {
        "happy": 2.4, "joy": 2.4, "joyful": 2.4, "glad": 1.9, "grateful": 2.2,
        "thankful": 2.1, "excited": 2.2, "proud": 2.0, "peaceful": 2.0, "calm": 1.6,
        "hopeful": 2.0, "optimistic": 2.1, "wonderful": 2.0, "great": 1.5, "good": 1.2,
        "better": 1.3, "smile": 1.8, "smiling": 1.8, "relieved": 2.0, "relief": 2.0,
        "loved": 2.1, "love": 1.7, "content": 1.8, "blessed": 2.0, "energized": 1.8,
        "amazing": 1.9, "cheerful": 2.1, "refreshed": 1.8, "progress": 1.4, "brightened": 1.9,
    },
    "Sad": {
        "sad": 2.5, "sadness": 2.5, "depressed": 2.6, "lonely": 2.4, "alone": 1.6,
        "empty": 2.2, "crying": 2.5, "cry": 2.2, "tears": 2.1, "heartbroken": 2.6,
        "hopeless": 2.5, "down": 1.6, "miserable": 2.5, "grief": 2.6, "sorrow": 2.5,
        "disappointed": 2.0, "defeated": 2.2, "unhappy": 2.3, "hurt": 1.8, "hurts": 1.9,
        "discouraged": 2.1, "worthless": 2.5, "numb": 2.0, "miss": 1.4, "blue": 1.5,
    },
    "Angry": {
        "angry": 2.6, "anger": 2.6, "furious": 2.7, "mad": 2.3, "irritated": 2.2,
        "irritating": 2.2, "annoyed": 2.1, "annoying": 2.0, "frustrated": 2.2,
        "infuriating": 2.6, "enraged": 2.7, "hate": 2.1, "resentful": 2.3,
        "disrespectful": 2.1, "unfairly": 1.9, "unfair": 1.9, "scream": 2.0,
        "sick": 1.3, "blamed": 1.8, "dismissive": 2.0, "patience": 1.4, "boil": 1.8,
    },
    "Anxiety": {
        "anxious": 2.7, "anxiety": 2.7, "worried": 2.3, "worry": 2.2, "worrying": 2.3,
        "nervous": 2.4, "restless": 2.2, "uneasy": 2.2, "overthinking": 2.5,
        "spiraling": 2.4, "racing": 2.0, "butterflies": 2.0, "tense": 1.9,
        "panicking": 2.3, "panic": 2.3, "uncertain": 1.7, "trembling": 1.9,
        "edge": 1.7, "what if": 2.0, "self-conscious": 2.0, "awake": 1.3,
    },
    "Fear": {
        "afraid": 2.6, "fear": 2.6, "scared": 2.6, "terrified": 2.8, "frightened": 2.6,
        "scary": 2.2, "unsafe": 2.3, "dread": 2.4, "nightmare": 2.3, "paralyzed": 2.3,
        "panicked": 2.3, "threat": 2.1, "danger": 2.2, "flinch": 1.9, "phobia": 2.4,
        "terrifying": 2.6, "horror": 2.4,
    },
    "Stress": {
        "stressed": 2.7, "stress": 2.6, "overwhelmed": 2.7, "overwhelming": 2.6,
        "burnout": 2.6, "burnt": 2.2, "exhausted": 2.3, "drained": 2.3,
        "pressure": 2.2, "pressured": 2.2, "deadlines": 2.2, "deadline": 2.1,
        "juggling": 2.0, "stretched": 2.0, "overloaded": 2.5, "headache": 1.6,
        "treadmill": 1.9, "assignments": 1.6, "duties": 1.5, "focus": 1.2,
    },
    "Neutral": {
        "okay": 1.1, "normal": 1.6, "ordinary": 1.8, "routine": 1.6, "steady": 1.5,
        "weather": 1.5, "grocery": 1.6, "dinner": 1.4, "emails": 1.5, "book": 1.3,
        "checking": 1.2, "browsing": 1.4, "nothing": 1.1, "moderate": 1.4,
    },
}

_NEGATED_POSITIVE_REDIRECT = ("happy", "good", "great", "okay", "fine", "calm", "peaceful", "hopeful")


@dataclass(frozen=True)
class EmotionPrediction:
    """Predicted emotion label, probability distribution, and model provenance."""

    emotion: str
    confidence: float
    scores: dict[str, float]
    model_used: str

    def to_dict(self) -> dict[str, object]:
        return {
            "emotion": self.emotion,
            "confidence": round(self.confidence, 4),
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
            "model_used": self.model_used,
        }


def _softmax(logits: dict[str, float]) -> dict[str, float]:
    max_v = max(logits.values())
    exps = {k: math.exp(v - max_v) for k, v in logits.items()}
    total = sum(exps.values()) or 1.0
    return {k: exps[k] / total for k in EMOTION_LABELS}


class EmotionClassifier:
    """Hybrid Emotion Recognition module supporting Transformer, Bi-LSTM, and Contextual scoring."""

    def __init__(self) -> None:
        self._hf_pipeline: Any = None
        self._bilstm_bundle: dict[str, Any] | None = None
        self._active_backend: str = "contextual-hybrid"
        self._initialized = False

    def _try_load_transformer(self) -> bool:
        local_dir: Path = settings.local_transformer_dir
        has_local_tf = local_dir.exists() and (local_dir / "config.json").exists()
        wants_hf = settings.enable_hf_download or settings.model_backend in ("transformer", "hf")
        if not has_local_tf and not wants_hf:
            return False

        try:
            from transformers import pipeline
        except ImportError:
            return False

        if has_local_tf:
            try:
                self._hf_pipeline = pipeline(
                    "text-classification",
                    model=str(local_dir),
                    tokenizer=str(local_dir),
                    top_k=None,
                    truncation=True,
                )
                self._active_backend = "local-finetuned-transformer"
                return True
            except Exception:
                self._hf_pipeline = None

        if wants_hf:
            try:
                self._hf_pipeline = pipeline(
                    "text-classification",
                    model=settings.hf_emotion_model,
                    top_k=None,
                    truncation=True,
                    local_files_only=not settings.enable_hf_download,
                )
                self._active_backend = f"transformer:{settings.hf_emotion_model}"
                return True
            except Exception:
                self._hf_pipeline = None
        return False

    def _try_load_pytorch_checkpoint(self, ckpt_path: Path, backend_name: str) -> bool:
        if not ckpt_path.exists():
            return False
        try:
            import torch
            from ml.models import (
                BiLSTMEmotionClassifier,
                TransformerEncoderClassifier,
                Vocabulary,
            )

            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            vocab = Vocabulary.from_dict(checkpoint["vocab"])
            labels = tuple(checkpoint["labels"])
            arch = checkpoint.get("arch", "bilstm")
            if arch == "transformer_encoder":
                model = TransformerEncoderClassifier(
                    vocab_size=len(vocab),
                    num_classes=len(labels),
                    embed_dim=int(checkpoint.get("embed_dim", 128)),
                    num_heads=int(checkpoint.get("num_heads", 4)),
                    num_layers=int(checkpoint.get("num_layers", 2)),
                    ff_dim=int(checkpoint.get("ff_dim", 256)),
                    max_len=int(checkpoint.get("max_len", 64)),
                )
            else:
                model = BiLSTMEmotionClassifier(
                    vocab_size=len(vocab),
                    num_classes=len(labels),
                    embed_dim=int(checkpoint.get("embed_dim", 128)),
                    hidden_dim=int(checkpoint.get("hidden_dim", 128)),
                    num_layers=int(checkpoint.get("num_layers", 2)),
                )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            self._bilstm_bundle = {
                "model": model,
                "vocab": vocab,
                "labels": labels,
                "max_len": int(checkpoint.get("max_len", 64)),
                "ckpt_path": ckpt_path,
                "arch": arch,
            }
            self._active_backend = backend_name
            return True
        except Exception:
            self._bilstm_bundle = None
            return False

    def _ensure_loaded(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        if settings.model_backend == "contextual":
            self._active_backend = "contextual-hybrid"
            return
        if settings.model_backend == "bilstm":
            if self._try_load_pytorch_checkpoint(settings.local_bilstm_path, "pytorch-bilstm-attention"):
                return
        if self._try_load_transformer():
            return
        if self._try_load_pytorch_checkpoint(
            settings.local_transformer_encoder_path, "pytorch-transformer-encoder"
        ):
            return
        self._try_load_pytorch_checkpoint(settings.local_bilstm_path, "pytorch-bilstm-attention")

    def reload(self) -> str:
        """Reload model weights from disk (used after continuous learning updates)."""
        self._hf_pipeline = None
        self._bilstm_bundle = None
        self._active_backend = "contextual-hybrid"
        self._initialized = False
        self._ensure_loaded()
        return self._active_backend

    @property
    def active_neural_bundle(self) -> dict[str, Any] | None:
        self._ensure_loaded()
        return self._bilstm_bundle

    def _contextual_scores(self, prep: PreprocessedText) -> dict[str, float]:
        logits: dict[str, float] = {label: 0.05 for label in EMOTION_LABELS}
        logits["Neutral"] = 0.65

        tokens = prep.tokens
        text_lower = prep.cleaned_text

        # Multi-word phrase cues
        if "what if" in text_lower or "panic attack" in text_lower:
            logits["Anxiety"] += 2.2
        if "burnt out" in text_lower or "burn out" in text_lower or "stretched too thin" in text_lower:
            logits["Stress"] += 2.5
        if "blood boil" in text_lower or "sick and tired" in text_lower:
            logits["Angry"] += 2.4
        if "want to die" in text_lower or "hurt myself" in text_lower:
            logits["Sad"] += 2.6

        negation_window = 0
        for tok in tokens:
            if tok in {"not", "no", "never", "hardly", "barely", "cannot", "without"}:
                negation_window = 3
                continue

            matched_any = False
            for emotion, weights in _EMOTION_LEXICON.items():
                if tok in weights:
                    matched_any = True
                    w = weights[tok]
                    if negation_window > 0 and emotion == "Happy" and tok in _NEGATED_POSITIVE_REDIRECT:
                        logits["Sad"] += w * 1.15
                        logits["Happy"] -= w * 0.6
                    elif negation_window > 0 and emotion in ("Sad", "Anxiety", "Stress", "Fear", "Angry"):
                        logits["Neutral"] += 0.9
                    else:
                        logits[emotion] += w
            if matched_any:
                logits["Neutral"] -= 0.15
            if negation_window > 0:
                negation_window -= 1

        if prep.exclamation_count > 0 and (logits["Angry"] > 1.0 or logits["Happy"] > 1.0):
            if logits["Angry"] > logits["Happy"]:
                logits["Angry"] += 0.35
            else:
                logits["Happy"] += 0.35

        return _softmax(logits)

    def _predict_transformer(self, text: str) -> dict[str, float] | None:
        if self._hf_pipeline is None:
            return None
        try:
            raw_outputs = self._hf_pipeline(text)
            items = raw_outputs[0] if isinstance(raw_outputs, list) and raw_outputs and isinstance(raw_outputs[0], list) else raw_outputs
            bucket: dict[str, float] = {label: 0.0 for label in EMOTION_LABELS}
            for item in items:
                raw_label = str(item["label"]).lower()
                score = float(item["score"])
                if raw_label.capitalize() in bucket:
                    bucket[raw_label.capitalize()] += score
                else:
                    mapped = HF_LABEL_TO_TARGET.get(raw_label, "Neutral")
                    bucket[mapped] += score
            total = sum(bucket.values()) or 1.0
            return {k: v / total for k, v in bucket.items()}
        except Exception:
            return None

    def _predict_bilstm(self, prep: PreprocessedText) -> dict[str, float] | None:
        if self._bilstm_bundle is None:
            return None
        import torch

        vocab = self._bilstm_bundle["vocab"]
        model = self._bilstm_bundle["model"]
        labels = self._bilstm_bundle["labels"]
        max_len = self._bilstm_bundle["max_len"]
        encoded = vocab.encode(prep.tokens, max_len=max_len)
        tensor = torch.tensor([encoded], dtype=torch.long)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=-1)[0].tolist()
        mapped = {label: 0.0 for label in EMOTION_LABELS}
        for label, prob in zip(labels, probs):
            if label in mapped:
                mapped[label] = float(prob)
        return mapped

    def _finalize_blend(
        self,
        model_scores: dict[str, float],
        contextual: dict[str, float],
        prep: PreprocessedText,
        base_model_weight: float,
    ) -> EmotionPrediction:
        """Blend neural probabilities with domain contextual & negation signals."""
        # When explicit negations appear, increase weight on negation-aware contextual scoring.
        model_weight = min(base_model_weight, 0.40) if prep.negation_count > 0 else base_model_weight
        ctx_weight = 1.0 - model_weight
        blended = {
            k: model_weight * model_scores.get(k, 0.0) + ctx_weight * contextual.get(k, 0.0)
            for k in EMOTION_LABELS
        }
        if prep.negation_count > 0 and contextual.get("Sad", 0.0) > contextual.get("Happy", 0.0):
            blended["Happy"] *= 0.45
        total = sum(blended.values()) or 1.0
        blended = {k: v / total for k, v in blended.items()}
        best = max(blended, key=blended.get)  # type: ignore[arg-type]
        return EmotionPrediction(
            emotion=best,
            confidence=blended[best],
            scores=blended,
            model_used=self._active_backend,
        )

    def predict(self, text: str, preprocessed: PreprocessedText | None = None) -> EmotionPrediction:
        """Predict 7-class emotion probabilities for a user message."""
        self._ensure_loaded()
        prep = preprocessed or preprocess_text(text)
        contextual = self._contextual_scores(prep)

        if self._hf_pipeline is not None:
            tf_scores = self._predict_transformer(prep.original_text or prep.cleaned_text)
            if tf_scores is not None:
                return self._finalize_blend(tf_scores, contextual, prep, base_model_weight=0.78)

        if self._bilstm_bundle is not None:
            bi_scores = self._predict_bilstm(prep)
            if bi_scores is not None:
                return self._finalize_blend(bi_scores, contextual, prep, base_model_weight=0.62)

        best = max(contextual, key=contextual.get)  # type: ignore[arg-type]
        return EmotionPrediction(
            emotion=best,
            confidence=contextual[best],
            scores=contextual,
            model_used="contextual-hybrid",
        )

    @property
    def backend_name(self) -> str:
        self._ensure_loaded()
        return self._active_backend
