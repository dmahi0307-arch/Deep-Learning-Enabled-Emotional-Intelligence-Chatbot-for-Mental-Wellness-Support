"""Continuous learning script: incorporate user feedback corrections into Bi-LSTM fine-tuning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
from ml.models import BiLSTMEmotionClassifier, Vocabulary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Bi-LSTM from user feedback logs.")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    db = WellnessDatabase(db_path=settings.database_path)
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
        print(f"Not enough labeled feedback samples yet ({len(texts)} found). Need at least 2.")
        return

    ckpt_path = settings.local_bilstm_path
    if not ckpt_path.exists():
        print(f"Base Bi-LSTM checkpoint not found at {ckpt_path}. Run ml/train_and_compare.py first.")
        return

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vocab = Vocabulary.from_dict(ckpt["vocab"])
    max_len = int(ckpt.get("max_len", 64))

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

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for x_b, y_b in loader:
            optimizer.zero_grad()
            loss = criterion(model(x_b), y_b)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y_b)
        print(f"Feedback fine-tune epoch {epoch}/{args.epochs} — loss: {total_loss / len(ds):.4f}")

    ckpt["model_state_dict"] = model.state_dict()
    torch.save(ckpt, ckpt_path)
    print(f"Updated checkpoint saved to {ckpt_path} using {len(texts)} feedback samples.")


if __name__ == "__main__":
    main()
