"""Continuous learning: incorporate user feedback corrections into neural model fine-tuning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import EMOTION_LABELS, settings
from backend.storage.database import WellnessDatabase
from ml.dataset import TokenizedEmotionDataset
from ml.label_mapping import EMOTION_TO_ID
from ml.models import BiLSTMEmotionClassifier, TransformerEncoderClassifier, Vocabulary


def _resolve_checkpoint_path(explicit_path: Path | None = None) -> Path | None:
    if explicit_path is not None:
        return explicit_path if explicit_path.exists() else None
    if settings.local_transformer_encoder_path.exists():
        return settings.local_transformer_encoder_path
    if settings.local_bilstm_path.exists():
        return settings.local_bilstm_path
    return None


def retrain_from_feedback_db(
    db: WellnessDatabase,
    ckpt_path: Path | None = None,
    epochs: int = 4,
    lr: float = 5e-4,
) -> dict[str, Any]:
    """Fine-tune the active PyTorch checkpoint using stored user feedback records."""
    rows = db.list_feedback(limit=1000)

    texts: list[str] = []
    labels: list[int] = []
    for row in rows:
        txt = (row.get("user_text") or "").strip()
        target = row.get("corrected_emotion") or (
            row.get("predicted_emotion") if int(row.get("rating", 0)) > 0 else None
        )
        if txt and target in EMOTION_TO_ID:
            texts.append(txt)
            labels.append(EMOTION_TO_ID[target])

    if len(texts) < 2:
        return {
            "updated": False,
            "reason": f"Need at least 2 labeled feedback samples for continuous learning ({len(texts)} found).",
            "samples_used": len(texts),
        }

    resolved_ckpt = _resolve_checkpoint_path(ckpt_path)
    if resolved_ckpt is None:
        return {
            "updated": False,
            "reason": "No local PyTorch checkpoint found. Run ml/train_and_compare.py first.",
            "samples_used": len(texts),
        }

    ckpt = torch.load(resolved_ckpt, map_location="cpu", weights_only=False)
    vocab = Vocabulary.from_dict(ckpt["vocab"])
    max_len = int(ckpt.get("max_len", 64))
    arch = ckpt.get("arch", "bilstm")

    if arch == "transformer_encoder":
        model: nn.Module = TransformerEncoderClassifier(
            vocab_size=len(vocab),
            num_classes=len(EMOTION_LABELS),
            embed_dim=int(ckpt.get("embed_dim", 128)),
            num_heads=int(ckpt.get("num_heads", 4)),
            num_layers=int(ckpt.get("num_layers", 2)),
            ff_dim=int(ckpt.get("ff_dim", 256)),
            max_len=max_len,
        )
    else:
        model = BiLSTMEmotionClassifier(
            vocab_size=len(vocab),
            num_classes=len(EMOTION_LABELS),
            embed_dim=int(ckpt.get("embed_dim", 128)),
            hidden_dim=int(ckpt.get("hidden_dim", 128)),
            num_layers=int(ckpt.get("num_layers", 2)),
        )
    model.load_state_dict(ckpt["model_state_dict"])

    ds = TokenizedEmotionDataset(texts, labels, vocab=vocab, max_len=max_len)
    loader = DataLoader(ds, batch_size=min(16, len(ds)), shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        total_loss = 0.0
        for x_b, y_b in loader:
            optimizer.zero_grad()
            loss = criterion(model(x_b), y_b)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y_b)
        losses.append(round(total_loss / len(ds), 4))

    ckpt["model_state_dict"] = model.state_dict()
    torch.save(ckpt, resolved_ckpt)

    run_record = db.log_continuous_learning(
        samples_used=len(texts),
        initial_loss=losses[0],
        final_loss=losses[-1],
        model_backend=arch,
    )
    return {
        "updated": True,
        "checkpoint": str(resolved_ckpt.name),
        "arch": arch,
        "samples_used": len(texts),
        "epochs": epochs,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "run_record": run_record,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune emotion model from user feedback logs.")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    db = WellnessDatabase(db_path=settings.database_path)
    result = retrain_from_feedback_db(db=db, epochs=args.epochs, lr=args.lr)
    print(result)


if __name__ == "__main__":
    main()
