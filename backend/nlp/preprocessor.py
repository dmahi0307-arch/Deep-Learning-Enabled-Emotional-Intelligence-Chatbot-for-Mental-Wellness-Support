"""Layer 2: NLP Preprocessing (cleaning, normalization, negation-safe tokenization)."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

CONTRACTIONS: dict[str, str] = {
    "i'm": "i am",
    "i've": "i have",
    "i'll": "i will",
    "i'd": "i would",
    "you're": "you are",
    "you've": "you have",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "what's": "what is",
    "can't": "cannot",
    "cannot": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "mustn't": "must not",
    "let's": "let us",
}

NEGATION_WORDS: frozenset[str] = frozenset(
    {"no", "not", "never", "neither", "nor", "nothing", "nowhere", "hardly", "barely", "cannot", "without"}
)

# Standard English stopwords intentionally EXCLUDING negations and intensity modifiers.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for",
        "from", "had", "has", "have", "he", "her", "hers", "him", "his", "i",
        "in", "is", "it", "its", "me", "my", "of", "on", "or", "our", "ours",
        "she", "that", "the", "their", "them", "they", "this", "to", "us",
        "was", "we", "were", "with", "you", "your", "yours",
    }
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_WHITESPACE_RE = re.compile(r"\s+")
_ELONGATION_RE = re.compile(r"(.)\1{2,}")
_NON_ALPHA_RE = re.compile(r"[^a-z0-9\s!?']")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


@dataclass(frozen=True)
class PreprocessedText:
    """Structured output of the NLP preprocessing pipeline."""

    original_text: str
    cleaned_text: str
    tokens: list[str]
    filtered_tokens: list[str]
    negation_count: int
    exclamation_count: int
    question_count: int
    word_count: int
    char_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "original_text": self.original_text,
            "cleaned_text": self.cleaned_text,
            "tokens": self.tokens,
            "filtered_tokens": self.filtered_tokens,
            "negation_count": self.negation_count,
            "exclamation_count": self.exclamation_count,
            "question_count": self.question_count,
            "word_count": self.word_count,
            "char_count": self.char_count,
        }


def _expand_contractions(text: str) -> str:
    words = text.split(" ")
    expanded: list[str] = []
    for word in words:
        stripped = word.strip(".,!?;:\"()")
        leading = word[: len(word) - len(word.lstrip(".,!?;:\"()"))]
        trailing = word[len(word.rstrip(".,!?;:\"()")) :]
        replacement = CONTRACTIONS.get(stripped, stripped)
        expanded.append(f"{leading}{replacement}{trailing}")
    return " ".join(expanded)


def preprocess_text(text: str) -> PreprocessedText:
    """Clean, normalize, and tokenize user text while preserving emotional cues.

    Args:
        text: Raw user message.

    Returns:
        PreprocessedText dataclass with tokens and structural cues.
    """
    raw = (text or "").strip()
    exclamation_count = raw.count("!")
    question_count = raw.count("?")

    normalized = html.unescape(raw).lower()
    normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")
    normalized = _URL_RE.sub(" ", normalized)
    normalized = _MENTION_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    normalized = _expand_contractions(normalized)
    normalized = _ELONGATION_RE.sub(r"\1\1", normalized)
    cleaned = _NON_ALPHA_RE.sub(" ", normalized)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    tokens = _TOKEN_RE.findall(cleaned)
    filtered_tokens = [tok for tok in tokens if tok not in STOPWORDS]
    negation_count = sum(1 for tok in tokens if tok in NEGATION_WORDS)

    return PreprocessedText(
        original_text=raw,
        cleaned_text=cleaned,
        tokens=tokens,
        filtered_tokens=filtered_tokens,
        negation_count=negation_count,
        exclamation_count=exclamation_count,
        question_count=question_count,
        word_count=len(tokens),
        char_count=len(raw),
    )
