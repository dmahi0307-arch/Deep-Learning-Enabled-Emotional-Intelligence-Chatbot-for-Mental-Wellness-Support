"""PyTorch Deep Learning architectures (LSTM, Attention Bi-LSTM, and Transformer helpers)."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import torch
import torch.nn as nn


class Vocabulary:
    """Word-level vocabulary fit strictly on training split tokens."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    PAD_IDX = 0
    UNK_IDX = 1

    def __init__(self, min_freq: int = 2, max_size: int = 25000) -> None:
        self.min_freq = min_freq
        self.max_size = max_size
        self.token_to_idx: dict[str, int] = {
            self.PAD_TOKEN: self.PAD_IDX,
            self.UNK_TOKEN: self.UNK_IDX,
        }
        self.idx_to_token: list[str] = [self.PAD_TOKEN, self.UNK_TOKEN]

    def fit(self, tokenized_texts: Iterable[list[str]]) -> "Vocabulary":
        counts: Counter[str] = Counter()
        for tokens in tokenized_texts:
            counts.update(tokens)
        most_common = [
            tok for tok, freq in counts.most_common(self.max_size) if freq >= self.min_freq
        ]
        for tok in most_common:
            if tok not in self.token_to_idx:
                self.token_to_idx[tok] = len(self.idx_to_token)
                self.idx_to_token.append(tok)
        return self

    def encode(self, tokens: list[str], max_len: int = 64) -> list[int]:
        ids = [self.token_to_idx.get(tok, self.UNK_IDX) for tok in tokens[:max_len]]
        if len(ids) < max_len:
            ids.extend([self.PAD_IDX] * (max_len - len(ids)))
        return ids

    def __len__(self) -> int:
        return len(self.idx_to_token)

    def to_dict(self) -> dict[str, object]:
        return {
            "min_freq": self.min_freq,
            "max_size": self.max_size,
            "idx_to_token": self.idx_to_token,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Vocabulary":
        vocab = cls(min_freq=int(data["min_freq"]), max_size=int(data["max_size"]))
        idx_to_token = list(data["idx_to_token"])  # type: ignore[arg-type]
        vocab.idx_to_token = idx_to_token
        vocab.token_to_idx = {tok: idx for idx, tok in enumerate(idx_to_token)}
        return vocab


def _masked_mean_pool(outputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.unsqueeze(-1).float()
    summed = (outputs * mask_f).sum(dim=1)
    lengths = mask_f.sum(dim=1).clamp(min=1.0)
    return summed / lengths


class LSTMEmotionClassifier(nn.Module):
    """Multi-layer LSTM sequence classifier for emotion and sentiment detection."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=Vocabulary.PAD_IDX)
        self.embed_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = input_ids != Vocabulary.PAD_IDX
        embedded = self.embed_drop(self.embedding(input_ids))
        outputs, _ = self.lstm(embedded)
        pooled = _masked_mean_pool(outputs, mask)
        return self.classifier(pooled)


class AdditiveAttention(nn.Module):
    """Bahdanau-style additive attention pooling over non-padding tokens."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, sequence_outputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.scorer(sequence_outputs).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (sequence_outputs * weights).sum(dim=1)


class BiLSTMEmotionClassifier(nn.Module):
    """Bidirectional LSTM with additive self-attention for contextual emotion recognition."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=Vocabulary.PAD_IDX)
        self.embed_drop = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        bi_dim = hidden_dim * 2
        self.attention = AdditiveAttention(bi_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(bi_dim * 2),
            nn.Linear(bi_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = input_ids != Vocabulary.PAD_IDX
        embedded = self.embed_drop(self.embedding(input_ids))
        outputs, _ = self.bilstm(embedded)
        attn_vec = self.attention(outputs, mask)
        mean_vec = _masked_mean_pool(outputs, mask)
        combined = torch.cat([attn_vec, mean_vec], dim=1)
        return self.head(combined)
