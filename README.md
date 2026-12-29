# Solace — Deep Learning–Enabled Emotional Intelligence Chatbot for Mental Wellness Support

**Solace** is a personalized mental wellness companion and deep learning NLP platform featuring user authentication, multi-theme customization (*Warm Sanctuary*, *Midnight Calm*, *Misty Lavender*), a **Daily Sanctuary** check-in & wellness habit tracker, a **CBT Thought Reframing Journal**, guided breathing + Web Audio ambient soundscapes, context-aware empathetic chat, mood analytics, and continuous learning feedback.

> **Demo Login:** Click **Continue as Demo Explorer** on the welcome screen (or sign in with `demo` / `demo1234`), or create your own private account via **Create Account**.
>
> **Disclaimer:** Solace is a supplementary emotional support and self-monitoring tool. It does **not** perform clinical diagnosis or replace professional mental healthcare.

---

## System Architecture

```
User Input (Text / Voice) + Chat History Display
   │
   ▼
[NLP Processing] ──► Cleaning, Contractions, Negation-Safe Tokens, Word/Sentence Embedding, Transformer Encoder
   │
   ▼
[Emotion Detection Module]
   ├── Deep Learning Model: 7 emotions (Happy, Sad, Angry, Anxiety, Fear, Stress, Neutral)
   ├── Sentiment Analysis: Negative / Neutral / Positive + Polarity Score (-1.0 to +1.0)
   └── Risk Detection: Multi-level screening for severe distress / self-harm cues
   │
   ▼
[Response Generation & Wellness Support]
   ├── Intent Recognition (crisis, breathing, affirmation, stress relief, sharing, greeting)
   ├── Context-Aware Response Generation (Transformer Decoder / Gemini / Empathetic Context Engine)
   └── Wellness Recommendations (stress relief tips, guided breathing, positive affirmations, mood tracking, helplines)
   │
   ▼
[Data Storage, Analytics & Feedback Loop]
   ├── SQLite Persistence (+ optional Firebase Realtime Database mirror)
   ├── Analytics & Insights (Mood Trends, Emotion Donut Chart, Wellness Bar Insights, Risk Alerts)
   └── Feedback Loop (👍 / 👎 + emotion corrections + live Continuous Learning via POST /api/feedback/retrain)
```

---

## Project Structure

```text
├── backend/
│   ├── main.py                  # FastAPI server & REST API + static UI hosting
│   ├── config.py                # Emotion taxonomy, polarity weights, helplines, settings
│   ├── auth/security.py         # PBKDF2-HMAC-SHA256 password hashing & HMAC session tokens
│   ├── nlp/
│   │   ├── preprocessor.py      # Text cleaning, contraction expansion, negation-preserving tokens
│   │   ├── embeddings.py        # Contextual word/sentence embeddings & semantic similarity
│   │   └── voice.py             # Offline Whisper tiny.en audio transcription & WAV PCM decoder
│   ├── ml/
│   │   ├── emotion_classifier.py # Transformer Encoder -> Bi-LSTM -> Contextual hybrid classifier
│   │   ├── sentiment_analyzer.py # Sentiment polarity & probability engine
│   │   └── safety.py            # Crisis & acute distress risk detector
│   ├── chatbot/
│   │   ├── intent.py            # Conversational intent classification
│   │   ├── wellness.py          # Breathing guides, tips, affirmations, helplines
│   │   └── response_generator.py # Multi-turn context-aware & Transformer Decoder response engine
│   ├── storage/
│   │   ├── database.py          # SQLite persistence (profiles, chats, mood logs, feedback, CL runs)
│   │   ├── firebase_sync.py     # Optional Firebase Realtime DB mood mirror
│   │   └── seed.py              # Sample wellness conversations, mood logs, and feedback seeder
│   └── analytics/insights.py    # Mood trends, distributions, insights, risk alerts
├── data/
│   ├── datasets/                # Processed GoEmotions train/val/test & curated wellness CSVs
│   └── wellness_chatbot.db      # Pre-seeded SQLite database ready for immediate dashboard preview
├── ml/
│   ├── label_mapping.py         # GoEmotions 28-label -> 7 Wellness Emotions & 3 Sentiments
│   ├── dataset.py               # GoEmotions / CSV loader, data audit, strict train/val/test split
│   ├── models.py                # PyTorch Vocabulary, LSTM, Attention Bi-LSTM, Transformer Encoder
│   ├── train_and_compare.py     # Comparative evaluation (TF-IDF, LSTM, Bi-LSTM, Transformer Encoder)
│   └── retrain_from_feedback.py # Continuous learning fine-tuning from user feedback
├── notebooks/
│   └── emotion_intelligence_eda_and_modeling.ipynb
├── frontend/
│   ├── index.html               # Calm Mental Wellness Web UI (Chat, Analytics, Toolkit, Model Info)
│   ├── styles.css
│   └── app.js
├── tests/
│   ├── test_nlp_and_safety.py
│   ├── test_models_and_chatbot.py
│   ├── test_api_and_storage.py
│   └── test_dataset_and_seeding.py
├── requirements.txt
└── .env.example
```

---

## Quick Start

### 1. Set Up Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Datasets & Pre-Seeded Database
Clean, deduplicated CSV datasets live in `data/datasets/` (`goemotions_wellness_{train,val,test}.csv` and `curated_wellness_samples.csv`), and a pre-seeded SQLite database is included at `data/wellness_chatbot.db`.
To re-export CSVs or reset and re-seed the database:
```bash
python -m ml.dataset --export
python -m backend.storage.seed --force
```

### 3. Train & Benchmark the Deep Learning Models (Optional before first run)
Run the comparative training pipeline (loads Google **GoEmotions** via HuggingFace `datasets`, or falls back to the built-in curated wellness dataset offline, trains TF-IDF, PyTorch LSTM, and PyTorch Attention Bi-LSTM, saves `models/checkpoints/bilstm_emotion.pt`, and generates evaluation plots):
```bash
# Fast benchmark run
python ml/train_and_compare.py --mode quick --epochs 12

# Full GoEmotions training (+ optional DistilBERT fine-tuning)
python ml/train_and_compare.py --mode full --epochs 15 --train-transformer
```

### 4. Launch the Web Application
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Open **http://127.0.0.1:8000** in your browser.

### 5. Run Automated Tests
```bash
pytest -v
```

---

## Optional Integrations (.env)
Copy `.env.example` to `.env` to configure optional services:
- **Pretrained HuggingFace Transformers (Encoder):** Set `ENABLE_HF_DOWNLOAD=true` to pull `j-hartmann/emotion-english-distilroberta-base` and `cardiffnlp/twitter-roberta-base-sentiment-latest`.
- **Local HuggingFace Transformer Decoder:** Set `ENABLE_HF_DECODER=true` (defaults to `google/flan-t5-small`) for seq2seq context-aware response generation.
- **Firebase Realtime Database:** Set `FIREBASE_DB_URL` (and optional `FIREBASE_AUTH_TOKEN`) to mirror mood logs to Firebase.
- **Gemini LLM Response Decoder:** Set `GEMINI_API_KEY` to augment context-aware responses with Gemini while retaining full emotion/safety/wellness telemetry.
