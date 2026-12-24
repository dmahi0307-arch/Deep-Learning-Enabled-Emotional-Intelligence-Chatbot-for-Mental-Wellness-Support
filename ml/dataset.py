"""Dataset loading, quality auditing, splitting, and PyTorch Dataset utilities."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from backend.nlp.preprocessor import preprocess_text
from ml.label_mapping import (
    EMOTION_TO_ID,
    EMOTION_TO_SENTIMENT,
    SENTIMENT_TO_ID,
    map_goemotion_names,
)
from ml.models import Vocabulary

# Built-in mental wellness corpus for offline smoke tests and domain augmentation
WELLNESS_CURATED_SAMPLES: list[tuple[str, str]] = [
    # Happy
    ("I feel really peaceful and grateful for how today went.", "Happy"),
    ("I finally finished my project and I am so proud of myself!", "Happy"),
    ("Talking with my friend made me smile and feel hopeful again.", "Happy"),
    ("I woke up feeling refreshed, energized, and optimistic.", "Happy"),
    ("Good news today, everything worked out way better than expected!", "Happy"),
    ("I am genuinely happy and proud of the progress I have made this week.", "Happy"),
    ("Meditation really lifted my mood and I feel calm and joyful.", "Happy"),
    ("Thank you so much for listening, that really brightened my day.", "Happy"),
    ("I am feeling confident, loved, and content right now.", "Happy"),
    ("Had a wonderful walk outside and my spirits are super high!", "Happy"),
    # Sad
    ("I feel empty and lonely today, like nobody really understands me.", "Sad"),
    ("I have been crying on and off all afternoon and feel heartbroken.", "Sad"),
    ("Nothing brings me joy anymore and everything feels heavy.", "Sad"),
    ("I miss how things used to be and feel deeply disappointed.", "Sad"),
    ("I am not happy at all today, just feeling down and defeated.", "Sad"),
    ("It hurts so much when I try my best and still fall short.", "Sad"),
    ("I feel left out and discouraged about my future.", "Sad"),
    ("Lately I wake up feeling hopeless and full of sorrow.", "Sad"),
    ("Grief comes in waves and today it feels really hard to bear.", "Sad"),
    ("I feel miserable and tired of pretending I am okay.", "Sad"),
    # Angry
    ("I am furious about how unfairly they treated me at work!", "Angry"),
    ("Everything is irritating me right now and I want to scream.", "Angry"),
    ("Why do people keep ignoring boundaries? It makes me so mad!", "Angry"),
    ("I am sick and tired of being blamed for things I did not do.", "Angry"),
    ("That comment made my blood boil, I am completely enraged.", "Angry"),
    ("I feel frustrated and angry because nobody is listening to me.", "Angry"),
    ("I hate how disrespectful and dismissive that meeting was.", "Angry"),
    ("I am annoyed beyond words and losing my patience quickly.", "Angry"),
    ("It is infuriating that all my hard work was tossed aside.", "Angry"),
    ("I cannot stand being lied to like this, it makes me resentful.", "Angry"),
    # Anxiety
    ("My heart is racing and I cannot stop worrying about tomorrow.", "Anxiety"),
    ("I feel restless, nervous, and on edge about the upcoming exam.", "Anxiety"),
    ("What if everything goes wrong? My thoughts will not slow down.", "Anxiety"),
    ("I have butterflies in my stomach and feel uneasy about this decision.", "Anxiety"),
    ("I feel anxious checking my phone constantly for bad news.", "Anxiety"),
    ("Overthinking every tiny mistake is keeping me awake at night.", "Anxiety"),
    ("I am nervous and trembling before my presentation today.", "Anxiety"),
    ("I feel tense and worried that I might let everyone down.", "Anxiety"),
    ("My mind keeps spiraling into worst-case scenarios.", "Anxiety"),
    ("Social gatherings make me super anxious and self-conscious.", "Anxiety"),
    # Fear
    ("I am terrified of what might happen if I lose this opportunity.", "Fear"),
    ("Walking home alone in the dark scared me so much.", "Fear"),
    ("I feel afraid and unsafe whenever they start shouting.", "Fear"),
    ("The medical test results scare me and I am trembling with dread.", "Fear"),
    ("I had a nightmare and woke up paralyzed with fear.", "Fear"),
    ("I am scared to speak up because I fear harsh rejection.", "Fear"),
    ("Sudden loud noises make me flinch and feel panicked.", "Fear"),
    ("I feel frightened about facing such a huge change alone.", "Fear"),
    ("Fear of failure stops me from even trying new things.", "Fear"),
    ("My chest feels tight because I am genuinely scared right now.", "Fear"),
    # Stress
    ("I feel stressed and overwhelmed with all these tight deadlines.", "Stress"),
    ("Work pressure and family duties are burning me out completely.", "Stress"),
    ("I have too many tasks piling up and zero time to catch my breath.", "Stress"),
    ("I am exhausted from juggling classes, assignments, and a job.", "Stress"),
    ("My shoulders are stiff and I have a headache from constant stress.", "Stress"),
    ("Every week feels like an endless treadmill and I feel drained.", "Stress"),
    ("I am stretched way too thin and struggling to keep up.", "Stress"),
    ("Back-to-back exams have me feeling completely burnt out.", "Stress"),
    ("I feel pressured from every direction and cannot focus.", "Stress"),
    ("Too much responsibility all at once is making me feel overwhelmed.", "Stress"),
    # Neutral
    ("I went to the grocery store and cooked dinner this evening.", "Neutral"),
    ("Can you tell me how emotional trend tracking works in this app?", "Neutral"),
    ("Today was pretty ordinary, nothing particularly good or bad happened.", "Neutral"),
    ("I am checking in for my daily mental wellness log.", "Neutral"),
    ("The weather outside is cloudy and around twenty-two degrees.", "Neutral"),
    ("I read a couple of chapters of my book before lunch.", "Neutral"),
    ("Just browsing the wellness tips and exercises available here.", "Neutral"),
    ("I finished my morning routine and started answering emails.", "Neutral"),
    ("Let us talk about general mindfulness habits for daily life.", "Neutral"),
    ("Everything is fairly steady and normal at the moment.", "Neutral"),
]


@dataclass
class DatasetBundle:
    """Strictly separated train, validation, and test DataFrames + audit report."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    audit: dict[str, object]


def build_curated_dataframe(repeat_augment: int = 1) -> pd.DataFrame:
    """Create a clean DataFrame from the curated mental-wellness sample set."""
    rows = []
    for _ in range(repeat_augment):
        for text, emotion in WELLNESS_CURATED_SAMPLES:
            rows.append(
                {
                    "text": text,
                    "emotion": emotion,
                    "sentiment": EMOTION_TO_SENTIMENT[emotion],
                    "emotion_id": EMOTION_TO_ID[emotion],
                    "sentiment_id": SENTIMENT_TO_ID[EMOTION_TO_SENTIMENT[emotion]],
                }
            )
    return pd.DataFrame(rows)


def load_goemotions_splits(
    max_train: int | None = None,
    max_val: int | None = None,
    max_test: int | None = None,
    max_train_per_class: int | None = 3500,
    include_wellness_seed: bool = True,
    seed: int = 42,
) -> DatasetBundle:
    """Load and clean Google GoEmotions (simplified) mapped to 7 wellness emotions + 3 sentiments.

    Splits strictly before any augmentation so validation and test sets contain zero leaked samples.
    Falls back to the curated wellness dataset if HuggingFace datasets cannot be loaded.
    """
    audit: dict[str, object] = {"source": "go_emotions", "dropped_null_or_empty": 0, "dropped_unmapped": 0}
    from pathlib import Path

    data_root = Path(__file__).resolve().parent.parent / "data"
    datasets_dir = data_root / "datasets"
    csv_train = datasets_dir / "goemotions_wellness_train.csv"
    csv_val = datasets_dir / "goemotions_wellness_val.csv"
    csv_test = datasets_dir / "goemotions_wellness_test.csv"

    try:
        raw_dir = data_root / "raw"
        disk_dir = raw_dir / "go_emotions_disk"
        cache_dir = raw_dir / "hf_cache"

        if not disk_dir.exists() and csv_train.exists() and csv_val.exists() and csv_test.exists():
            audit["source"] = "go_emotions_csv"
            train_df = pd.read_csv(csv_train).dropna(subset=["text", "emotion"]).reset_index(drop=True)
            val_df = pd.read_csv(csv_val).dropna(subset=["text", "emotion"]).reset_index(drop=True)
            test_df = pd.read_csv(csv_test).dropna(subset=["text", "emotion"]).reset_index(drop=True)
            if max_train is not None and len(train_df) > max_train:
                train_df = train_df.sample(n=max_train, random_state=seed).reset_index(drop=True)
            if max_val is not None and len(val_df) > max_val:
                val_df = val_df.sample(n=max_val, random_state=seed).reset_index(drop=True)
            if max_test is not None and len(test_df) > max_test:
                test_df = test_df.sample(n=max_test, random_state=seed).reset_index(drop=True)
            audit["train_rows"] = len(train_df)
            audit["val_rows"] = len(val_df)
            audit["test_rows"] = len(test_df)
            audit["train_distribution"] = train_df["emotion"].value_counts().to_dict()
            return DatasetBundle(train_df=train_df, val_df=val_df, test_df=test_df, audit=audit)

        from datasets import load_dataset, load_from_disk

        if disk_dir.exists():
            ds = load_from_disk(str(disk_dir))
        else:
            cache_dir.mkdir(parents=True, exist_ok=True)
            ds = load_dataset(
                "google-research-datasets/go_emotions",
                "simplified",
                cache_dir=str(cache_dir),
            )
        label_names = ds["train"].features["labels"].feature.names

        def _convert_split(split_ds, limit: int | None) -> pd.DataFrame:
            records = []
            dropped_empty = 0
            dropped_unmapped = 0
            for item in split_ds:
                raw_text = item.get("text")
                if not isinstance(raw_text, str) or not raw_text.strip():
                    dropped_empty += 1
                    continue
                names = [label_names[i] for i in item.get("labels", []) if 0 <= i < len(label_names)]
                emotion = map_goemotion_names(names)
                if emotion is None:
                    dropped_unmapped += 1
                    continue
                sentiment = EMOTION_TO_SENTIMENT[emotion]
                records.append(
                    {
                        "text": raw_text.strip(),
                        "emotion": emotion,
                        "sentiment": sentiment,
                        "emotion_id": EMOTION_TO_ID[emotion],
                        "sentiment_id": SENTIMENT_TO_ID[sentiment],
                    }
                )
            audit["dropped_null_or_empty"] = int(audit["dropped_null_or_empty"]) + dropped_empty
            audit["dropped_unmapped"] = int(audit["dropped_unmapped"]) + dropped_unmapped
            df = pd.DataFrame(records).drop_duplicates(subset=["text"]).reset_index(drop=True)
            if limit is not None and len(df) > limit:
                df = df.sample(n=limit, random_state=seed).reset_index(drop=True)
            return df

        train_df = _convert_split(ds["train"], max_train)
        if max_train_per_class is not None:
            train_df = (
                pd.concat(
                    [
                        grp.sample(n=min(len(grp), max_train_per_class), random_state=seed)
                        for _, grp in train_df.groupby("emotion")
                    ],
                    ignore_index=True,
                )
                .sample(frac=1.0, random_state=seed)
                .reset_index(drop=True)
            )
        val_df = _convert_split(ds["validation"], max_val)
        test_df = _convert_split(ds["test"], max_test)

        if include_wellness_seed:
            seed_df = build_curated_dataframe(repeat_augment=1)
            s_train, s_rest = train_test_split(
                seed_df, test_size=0.3, stratify=seed_df["emotion"], random_state=seed
            )
            s_val, s_test = train_test_split(
                s_rest, test_size=0.5, stratify=s_rest["emotion"], random_state=seed
            )
            # Augment only training split to reinforce domain vocabulary without val/test leakage
            s_train_aug = pd.concat([s_train] * 6, ignore_index=True)
            train_df = pd.concat([train_df, s_train_aug], ignore_index=True).sample(
                frac=1.0, random_state=seed
            ).reset_index(drop=True)
            val_df = pd.concat([val_df, s_val], ignore_index=True)
            test_df = pd.concat([test_df, s_test], ignore_index=True)

    except Exception as exc:
        audit["source"] = f"curated_wellness_fallback ({type(exc).__name__})"
        full_df = build_curated_dataframe(repeat_augment=1)
        train_raw, rest_df = train_test_split(
            full_df, test_size=0.30, stratify=full_df["emotion"], random_state=seed
        )
        val_df, test_df = train_test_split(
            rest_df, test_size=0.50, stratify=rest_df["emotion"], random_state=seed
        )
        train_df = pd.concat([train_raw] * 6, ignore_index=True).sample(
            frac=1.0, random_state=seed
        ).reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

    audit["train_rows"] = len(train_df)
    audit["val_rows"] = len(val_df)
    audit["test_rows"] = len(test_df)
    audit["train_distribution"] = train_df["emotion"].value_counts().to_dict()
    return DatasetBundle(train_df=train_df, val_df=val_df, test_df=test_df, audit=audit)


class TokenizedEmotionDataset(Dataset):
    """PyTorch Dataset encoding preprocessed texts with a training-fit Vocabulary."""

    def __init__(
        self,
        texts: list[str],
        emotion_ids: list[int],
        vocab: Vocabulary,
        max_len: int = 64,
    ) -> None:
        self.encoded = [
            vocab.encode(preprocess_text(text).tokens, max_len=max_len) for text in texts
        ]
        self.labels = emotion_ids

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.encoded[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


def export_datasets_to_csv(output_dir: str | None = None, seed: int = 42) -> dict[str, int]:
    """Export clean, deduplicated GoEmotions wellness splits and curated samples to CSV."""
    from pathlib import Path

    out_dir = Path(output_dir) if output_dir else Path(__file__).resolve().parent.parent / "data" / "datasets"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_goemotions_splits(
        max_train_per_class=3500,
        include_wellness_seed=True,
        seed=seed,
    )
    train_df = bundle.train_df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    train_texts = set(train_df["text"])
    val_df = bundle.val_df[~bundle.val_df["text"].isin(train_texts)].drop_duplicates(subset=["text"]).reset_index(drop=True)
    seen_texts = train_texts | set(val_df["text"])
    test_df = bundle.test_df[~bundle.test_df["text"].isin(seen_texts)].drop_duplicates(subset=["text"]).reset_index(drop=True)

    curated_df = build_curated_dataframe(repeat_augment=1)

    train_df.to_csv(out_dir / "goemotions_wellness_train.csv", index=False, encoding="utf-8")
    val_df.to_csv(out_dir / "goemotions_wellness_val.csv", index=False, encoding="utf-8")
    test_df.to_csv(out_dir / "goemotions_wellness_test.csv", index=False, encoding="utf-8")
    curated_df.to_csv(out_dir / "curated_wellness_samples.csv", index=False, encoding="utf-8")

    return {
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "curated_rows": len(curated_df),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Dataset utilities and CSV export.")
    parser.add_argument("--export", action="store_true", help="Export clean CSV datasets to data/datasets/")
    args = parser.parse_args()
    if args.export:
        counts = export_datasets_to_csv()
        print("Exported datasets:", counts)
