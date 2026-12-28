"""Train and comparatively evaluate TF-IDF, LSTM, Attention Bi-LSTM, and Transformer models."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import EMOTION_LABELS
from backend.nlp.preprocessor import preprocess_text
from ml.dataset import TokenizedEmotionDataset, load_goemotions_splits
from ml.models import (
    BiLSTMEmotionClassifier,
    LSTMEmotionClassifier,
    TransformerEncoderClassifier,
    Vocabulary,
)


def _set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    weights = counts.sum() / (num_classes * counts)
    weights = np.clip(weights, 0.4, 8.0)
    return torch.tensor(weights, dtype=torch.float32)


def _evaluate_predictions(
    y_true: list[int], y_pred: list[int], label_names: tuple[str, ...]
) -> dict[str, Any]:
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(label_names)))).tolist()
    per_class = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(label_names))),
        target_names=list(label_names),
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "precision_macro": round(float(prec), 4),
        "recall_macro": round(float(rec), 4),
        "f1_macro": round(float(f1_macro), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def train_torch_classifier(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_weights: torch.Tensor,
    epochs: int,
    lr: float,
    save_path: Path | None = None,
    vocab: Vocabulary | None = None,
    max_len: int = 64,
    arch: str = "bilstm",
) -> dict[str, Any]:
    """Train a PyTorch sequence model with best-val-loss checkpointing and test evaluation."""
    start = time.perf_counter()
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += float(loss.item()) * len(y_batch)
        train_loss /= max(1, len(train_loader.dataset))

        model.eval()
        val_loss = 0.0
        val_preds: list[int] = []
        val_targets: list[int] = []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                logits = model(x_batch)
                loss = criterion(logits, y_batch)
                val_loss += float(loss.item()) * len(y_batch)
                val_preds.extend(logits.argmax(dim=-1).tolist())
                val_targets.extend(y_batch.tolist())
        val_loss /= max(1, len(val_loader.dataset))
        val_acc = accuracy_score(val_targets, val_preds)
        scheduler.step(val_loss)

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": round(float(val_acc), 4),
            }
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"[{model_name}] epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.2%}",
            flush=True,
        )

    model.load_state_dict(best_state)
    model.eval()
    test_preds: list[int] = []
    test_targets: list[int] = []
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            logits = model(x_batch)
            test_preds.extend(logits.argmax(dim=-1).tolist())
            test_targets.extend(y_batch.tolist())

    metrics = _evaluate_predictions(test_targets, test_preds, EMOTION_LABELS)
    metrics["model"] = model_name
    metrics["training_seconds"] = round(time.perf_counter() - start, 2)
    metrics["history"] = history

    if save_path is not None and vocab is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arch": arch,
                "model_state_dict": best_state,
                "vocab": vocab.to_dict(),
                "labels": list(EMOTION_LABELS),
                "max_len": max_len,
                "embed_dim": 128,
                "hidden_dim": 128,
                "num_heads": 4,
                "ff_dim": 256,
                "num_layers": 2,
            },
            save_path,
        )
    return metrics


def train_transformer_classifier(
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    test_texts: list[str],
    test_labels: list[int],
    model_checkpoint: str,
    output_dir: Path,
    epochs: int = 2,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Fine-tune DistilBERT/BERT sequence classifier on the split dataset."""
    from torch.utils.data import Dataset as TorchDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

    class HFDataset(TorchDataset):
        def __init__(self, texts: list[str], labels: list[int]) -> None:
            self.enc = tokenizer(
                texts, truncation=True, padding=True, max_length=96, return_tensors="pt"
            )
            self.labels = torch.tensor(labels, dtype=torch.long)

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {
                "input_ids": self.enc["input_ids"][idx],
                "attention_mask": self.enc["attention_mask"][idx],
                "labels": self.labels[idx],
            }

    train_ds = HFDataset(train_texts, train_labels)
    val_ds = HFDataset(val_texts, val_labels)
    test_ds = HFDataset(test_texts, test_labels)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_checkpoint,
        num_labels=len(EMOTION_LABELS),
        id2label={i: l for i, l in enumerate(EMOTION_LABELS)},
        label2id={l: i for i, l in enumerate(EMOTION_LABELS)},
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            out.loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                val_loss += float(out.loss.item()) * len(batch["labels"])
        val_loss /= max(1, len(val_ds))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    model.eval()
    preds: list[int] = []
    with torch.no_grad():
        for batch in test_loader:
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).logits
            preds.extend(logits.argmax(dim=-1).tolist())

    metrics = _evaluate_predictions(test_labels, preds, EMOTION_LABELS)
    metrics["model"] = f"Transformer ({model_checkpoint})"
    metrics["training_seconds"] = round(time.perf_counter() - start, 2)
    return metrics


def _save_plots(results: list[dict[str, Any]], best_cm: list[list[int]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion Matrix
    cm_arr = np.array(best_cm)
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks(range(len(EMOTION_LABELS)))
    ax.set_yticks(range(len(EMOTION_LABELS)))
    ax.set_xticklabels(EMOTION_LABELS, rotation=30, ha="right")
    ax.set_yticklabels(EMOTION_LABELS)
    ax.set_xlabel("Predicted Emotion")
    ax.set_ylabel("True Emotion")
    ax.set_title("Emotion Detection — Test Confusion Matrix")
    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                str(cm_arr[i, j]),
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # 2. Comparative Evaluation Chart
    names = [r["model"] for r in results]
    accs = [r["accuracy"] * 100 for r in results]
    f1s = [r["f1_macro"] * 100 for r in results]
    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    ax.bar(x - width / 2, accs, width, label="Accuracy (%)", color="#1a3c34")
    ax.bar(x + width / 2, f1s, width, label="Macro F1 (%)", color="#d99b52")
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison: Emotion Recognition on Test Split")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & compare emotion classifiers.")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-transformer", action="store_true")
    parser.add_argument("--transformer-model", default="distilbert-base-uncased")
    args = parser.parse_args()

    _set_seed(42)

    if args.mode == "quick":
        bundle = load_goemotions_splits(max_train=2400, max_val=400, max_test=400)
    else:
        bundle = load_goemotions_splits()

    train_texts = bundle.train_df["text"].tolist()
    train_y = bundle.train_df["emotion_id"].tolist()
    val_texts = bundle.val_df["text"].tolist()
    val_y = bundle.val_df["emotion_id"].tolist()
    test_texts = bundle.test_df["text"].tolist()
    test_y = bundle.test_df["emotion_id"].tolist()

    # Strict featurization ordering: fit ONLY on training split
    train_tokens = [preprocess_text(t).tokens for t in train_texts]
    vocab = Vocabulary(min_freq=1 if len(train_texts) < 1000 else 2, max_size=20000).fit(train_tokens)

    max_len = 64
    train_ds = TokenizedEmotionDataset(train_texts, train_y, vocab=vocab, max_len=max_len)
    val_ds = TokenizedEmotionDataset(val_texts, val_y, vocab=vocab, max_len=max_len)
    test_ds = TokenizedEmotionDataset(test_texts, test_y, vocab=vocab, max_len=max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    class_weights = _compute_class_weights(train_y, len(EMOTION_LABELS))
    results: list[dict[str, Any]] = []

    # 1. Baseline: TF-IDF + Logistic Regression
    t0 = time.perf_counter()
    tfidf_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=12000)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    tfidf_pipe.fit([preprocess_text(t).cleaned_text for t in train_texts], train_y)
    tfidf_preds = tfidf_pipe.predict([preprocess_text(t).cleaned_text for t in test_texts]).tolist()
    tfidf_metrics = _evaluate_predictions(test_y, tfidf_preds, EMOTION_LABELS)
    tfidf_metrics["model"] = "TF-IDF + LogisticRegression"
    tfidf_metrics["training_seconds"] = round(time.perf_counter() - t0, 2)
    results.append(tfidf_metrics)

    # 2. PyTorch LSTM
    lstm_model = LSTMEmotionClassifier(vocab_size=len(vocab), num_classes=len(EMOTION_LABELS))
    lstm_metrics = train_torch_classifier(
        model_name="LSTM",
        model=lstm_model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_weights=class_weights,
        epochs=args.epochs,
        lr=1.5e-3,
    )
    results.append(lstm_metrics)

    # 3. PyTorch Attention Bi-LSTM (saved as local DL checkpoint)
    bilstm_model = BiLSTMEmotionClassifier(vocab_size=len(vocab), num_classes=len(EMOTION_LABELS))
    bilstm_ckpt = ROOT_DIR / "models" / "checkpoints" / "bilstm_emotion.pt"
    bilstm_metrics = train_torch_classifier(
        model_name="Bi-LSTM + Attention",
        model=bilstm_model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_weights=class_weights,
        epochs=args.epochs,
        lr=1.5e-3,
        save_path=bilstm_ckpt,
        vocab=vocab,
        max_len=max_len,
        arch="bilstm",
    )
    results.append(bilstm_metrics)

    # 4. PyTorch Multi-Head Transformer Encoder (Context Understanding)
    tf_enc_model = TransformerEncoderClassifier(
        vocab_size=len(vocab),
        num_classes=len(EMOTION_LABELS),
        max_len=max_len,
    )
    tf_enc_ckpt = ROOT_DIR / "models" / "checkpoints" / "transformer_encoder_emotion.pt"
    tf_enc_metrics = train_torch_classifier(
        model_name="Transformer Encoder",
        model=tf_enc_model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_weights=class_weights,
        epochs=args.epochs,
        lr=1e-3,
        save_path=tf_enc_ckpt,
        vocab=vocab,
        max_len=max_len,
        arch="transformer_encoder",
    )
    results.append(tf_enc_metrics)

    # 5. Optional Fine-Tuned Pretrained Transformer (DistilBERT / BERT)
    if args.train_transformer:
        tf_metrics = train_transformer_classifier(
            train_texts=train_texts,
            train_labels=train_y,
            val_texts=val_texts,
            val_labels=val_y,
            test_texts=test_texts,
            test_labels=test_y,
            model_checkpoint=args.transformer_model,
            output_dir=ROOT_DIR / "models" / "emotion_transformer",
            epochs=2,
            batch_size=16,
        )
        results.append(tf_metrics)

    best_model = max(results, key=lambda r: r["f1_macro"])
    models_dir = ROOT_DIR / "models"
    _save_plots(results, best_model["confusion_matrix"], models_dir)

    report = {
        "dataset_audit": bundle.audit,
        "vocab_size": len(vocab),
        "best_model": best_model["model"],
        "models": [
            {
                "model": r["model"],
                "accuracy": r["accuracy"],
                "balanced_accuracy": r["balanced_accuracy"],
                "precision_macro": r["precision_macro"],
                "recall_macro": r["recall_macro"],
                "f1_macro": r["f1_macro"],
                "f1_weighted": r["f1_weighted"],
                "training_seconds": r["training_seconds"],
                "confusion_matrix": r["confusion_matrix"],
            }
            for r in results
        ],
    }
    (models_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("Dataset Audit:", json.dumps(bundle.audit, indent=2))
    print("\nModel Comparison Summary:")
    for r in report["models"]:
        print(
            f"- {r['model']}: Acc={r['accuracy']:.2%} | BalAcc={r['balanced_accuracy']:.2%} | "
            f"Precision={r['precision_macro']:.2%} | Recall={r['recall_macro']:.2%} | MacroF1={r['f1_macro']:.2%}"
        )


if __name__ == "__main__":
    main()
