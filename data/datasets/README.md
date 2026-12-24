# Wellness Emotion & Sentiment Datasets

This folder contains the deduplicated, preprocessed datasets used by the **Deep Learning–Enabled Emotional Intelligence Chatbot for Mental Wellness Support**:

| File | Rows | Description |
| --- | ---: | --- |
| `goemotions_wellness_train.csv` | 15,761 | Balanced training split mapped from Google GoEmotions (`simplified`) + curated wellness training examples across 7 emotions (`Happy`, `Sad`, `Angry`, `Anxiety`, `Fear`, `Stress`, `Neutral`) and 3 sentiments (`Positive`, `Neutral`, `Negative`). |
| `goemotions_wellness_val.csv` | 5,419 | Validation split (deduplicated against train). |
| `goemotions_wellness_test.csv` | 5,417 | Held-out test split (deduplicated against train and validation). |
| `curated_wellness_samples.csv` | 70 | Curated mental-wellness sample prompts covering all 7 target emotion classes. |

## Columns
- `text`: Input message text
- `emotion`: Target wellness emotion (`Happy`, `Sad`, `Angry`, `Anxiety`, `Fear`, `Stress`, `Neutral`)
- `sentiment`: Polarity (`Positive`, `Neutral`, `Negative`)
- `emotion_id`: Integer class ID (`0..6`)
- `sentiment_id`: Integer sentiment ID (`0..2`)

## Regenerate CSVs
```bash
python -m ml.dataset --export
```
