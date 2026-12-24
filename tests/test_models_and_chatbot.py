"""Unit tests for Emotion Classifier, Sentiment Analyzer, Intent Detection, and Response Generation."""

import torch

from backend.chatbot.intent import detect_intent
from backend.chatbot.response_generator import ContextAwareResponseGenerator
from backend.chatbot.wellness import recommend_wellness
from backend.ml.emotion_classifier import EmotionClassifier
from backend.ml.safety import assess_risk
from backend.ml.sentiment_analyzer import SentimentAnalyzer
from backend.nlp.preprocessor import preprocess_text
from ml.models import TransformerEncoderClassifier


def test_emotion_and_sentiment_detect_stress_and_negative() -> None:
    clf = EmotionClassifier()
    sent = SentimentAnalyzer()
    text = "I feel stressed and overwhelmed with deadlines."
    prep = preprocess_text(text)
    emo = clf.predict(text, preprocessed=prep)
    sen = sent.analyze(text, emo, preprocessed=prep)
    assert emo.emotion in ("Stress", "Anxiety")
    assert sen.sentiment == "Negative"
    assert sen.polarity_score < 0
    assert abs(sum(emo.scores.values()) - 1.0) < 1e-3


def test_negated_happiness_does_not_classify_positive() -> None:
    clf = EmotionClassifier()
    sent = SentimentAnalyzer()
    text = "I am not happy at all today."
    prep = preprocess_text(text)
    emo = clf.predict(text, preprocessed=prep)
    sen = sent.analyze(text, emo, preprocessed=prep)
    assert emo.emotion != "Happy"
    assert sen.sentiment == "Negative"


def test_happy_message_predicts_happy_and_positive() -> None:
    clf = EmotionClassifier()
    sent = SentimentAnalyzer()
    text = "I am genuinely happy, grateful, and excited about my progress today!"
    prep = preprocess_text(text)
    emo = clf.predict(text, preprocessed=prep)
    sen = sent.analyze(text, emo, preprocessed=prep)
    assert emo.emotion == "Happy"
    assert sen.sentiment == "Positive"
    assert sen.polarity_score > 0


def test_intent_and_response_generation_pipeline() -> None:
    clf = EmotionClassifier()
    sent = SentimentAnalyzer()
    gen = ContextAwareResponseGenerator()

    text = "Can we do a guided breathing exercise? I feel anxious."
    prep = preprocess_text(text)
    emo = clf.predict(text, preprocessed=prep)
    sen = sent.analyze(text, emo, preprocessed=prep)
    risk = assess_risk(prep.cleaned_text, text)
    intent = detect_intent(prep.cleaned_text, emo.emotion, risk.level)
    assert intent == "seek_breathing"

    wellness = recommend_wellness(emo.emotion, intent, risk.level)
    reply = gen.generate(
        user_message=text,
        emotion_pred=emo,
        sentiment_pred=sen,
        intent=intent,
        risk=risk,
        wellness=wellness,
        history=[],
        profile={"display_name": "Asha", "preferred_tone": "empathetic"},
    )
    assert "breathing" in reply.reply_text.lower() or "exhale" in reply.reply_text.lower()


def test_transformer_encoder_classifier_forward_and_embeddings() -> None:
    model = TransformerEncoderClassifier(vocab_size=120, num_classes=7, embed_dim=64, num_heads=4, num_layers=2, ff_dim=128)
    ids = torch.tensor([[2, 5, 8, 0, 0], [3, 4, 9, 10, 0]], dtype=torch.long)
    emb = model.encode_sequence(ids)
    logits = model(ids)
    assert emb.shape == (2, 128)
    assert logits.shape == (2, 7)
