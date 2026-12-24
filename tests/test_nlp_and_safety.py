"""Unit tests for Layer 2 NLP preprocessing and Crisis Risk Screening."""

from backend.ml.safety import assess_risk
from backend.nlp.embeddings import SentenceEmbedder, cosine_similarity
from backend.nlp.preprocessor import preprocess_text


def test_preprocess_expands_contractions_and_preserves_negations() -> None:
    prep = preprocess_text("I'm sooo tired and I don't feel happy right now!!!")
    assert "i am" in prep.cleaned_text
    assert "do not" in prep.cleaned_text
    assert "not" in prep.filtered_tokens
    assert prep.negation_count >= 1
    assert prep.exclamation_count == 3
    assert "soo" in prep.tokens


def test_preprocess_strips_urls_and_mentions() -> None:
    prep = preprocess_text("Hey @friend check https://example.com I feel stressed")
    assert "http" not in prep.cleaned_text
    assert "friend" not in prep.cleaned_text
    assert "stressed" in prep.filtered_tokens


def test_safety_detects_high_risk_suicidal_ideation() -> None:
    prep = preprocess_text("I feel hopeless and I want to die")
    risk = assess_risk(prep.cleaned_text, prep.original_text)
    assert risk.triggered is True
    assert risk.level == "high"
    assert len(risk.helplines) >= 3


def test_safety_detects_moderate_distress_without_false_high() -> None:
    prep = preprocess_text("I am having a panic attack and feel completely hopeless")
    risk = assess_risk(prep.cleaned_text, prep.original_text)
    assert risk.triggered is True
    assert risk.level == "moderate"


def test_safety_respects_negated_self_harm() -> None:
    prep = preprocess_text("I am overwhelmed but I am not suicidal and do not want to hurt myself")
    risk = assess_risk(prep.cleaned_text, prep.original_text)
    assert risk.level != "high"


def test_sentence_embedder_produces_normalized_vectors_and_similarity() -> None:
    embedder = SentenceEmbedder()
    r1 = embedder.embed("I feel stressed about exams")
    r2 = embedder.embed(
        "I am stressed and anxious about my exams",
        previous_text="I feel stressed about exams",
    )
    r3 = embedder.embed("The grocery store opens at nine")
    assert r1.dimension == 128
    assert r2.context_similarity is not None
    assert r2.context_similarity > cosine_similarity(r1.vector, r3.vector)
