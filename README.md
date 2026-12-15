# Deep Learning–Enabled Emotional Intelligence Chatbot for Mental Wellness Support

An interactive AI mental wellness web application and deep learning NLP pipeline designed to recognize fine-grained emotional states, analyze sentiment polarity, generate context-aware empathetic responses, surface personalized mental wellness exercises, track mood trends over time, and flag acute emotional distress with immediate crisis helpline guidance.

> **Disclaimer:** This system is a supplementary emotional support and self-monitoring tool. It does **not** perform clinical diagnosis or replace professional mental healthcare.

---

## System Architecture

```
User Input (Text / Voice)
   │
   ▼
[Layer 2: NLP Processing] ──► Contraction expansion, cleaning, negation-safe tokenization
   │
   ▼
[Layer 3: Deep Learning Emotion & Sentiment]
   ├── Emotion Detection: 7 classes (Happy, Sad, Angry, Anxiety, Fear, Stress, Neutral)
   ├── Sentiment Analysis: Positive / Neutral / Negative + Polarity Score (-1.0 to +1.0)
   └── Risk Detection: Multi-level screening for severe distress / self-harm cues
   │
   ▼
[Layer 4: Response & Wellness Support]
   ├── Intent Recognition (crisis, breathing, affirmation, stress relief, sharing, greeting)
   ├── Context-Aware Response Generator (conversation trajectory + tone preference + optional Gemini LLM)
   └── Wellness Recommendations (guided breathing exercises, affirmations, stress tips, helplines)
   │
   ▼
[Layer 5: Data Storage, Analytics & Feedback Loop]
   ├── SQLite Persistence (+ optional Firebase Realtime Database mirror)
   ├── Analytics Dashboard (Mood Trends, Emotion Distribution, Wellness Insights, Risk Alerts)
   └── Feedback Loop (👍 / 👎 + emotion corrections exported for continuous fine-tuning)
```

---

## Project Structure

```text
├── backend/
│   ├── main.py                  # FastAPI server & REST API + static UI hosting
│   ├── config.py                # Emotion taxonomy, polarity weights, helplines, settings
│   ├── nlp/preprocessor.py      # Text cleaning, contraction expansion, negation-preserving tokens
│   ├── ml/
│   │   ├── emotion_classifier.py # Transformer -> Bi-LSTM -> Contextual hybrid classifier
│   │   ├── sentiment_analyzer.py # Sentiment polarity & probability engine
│   │   └── safety.py            # Crisis & acute distress risk detector
│   ├── chatbot/
│   │   ├── intent.py            # Conversational intent classification
│   │   ├── wellness.py          # Breathing guides, tips, affirmations, helplines
│   │   └── response_generator.py # Multi-turn context-aware empathetic response engine
│   ├── storage/
│   │   ├── database.py          # SQLite persistence (profiles, chats, mood logs, feedback)
│   │   └── firebase_sync.py     # Optional Firebase Realtime DB mood mirror
│   └── analytics/insights.py    # Mood trends, distributions, insights, risk alerts
├── ml/
│   ├── label_mapping.py         # GoEmotions 28-label -> 7 Wellness Emotions & 3 Sentiments
│   ├── dataset.py               # GoEmotions loader, data audit, strict train/val/test split
│   ├── models.py                # PyTorch Vocabulary, LSTM, Attention Bi-LSTM architectures
│   ├── train_and_compare.py     # Comparative training & evaluation (TF-IDF, LSTM, Bi-LSTM, Transformer)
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
│   └── test_api_and_storage.py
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

### 2. Train & Benchmark the Deep Learning Models (Optional before first run)
Run the comparative training pipeline (loads Google **GoEmotions** via HuggingFace `datasets`, or falls back to the built-in curated wellness dataset offline, trains TF-IDF, PyTorch LSTM, and PyTorch Attention Bi-LSTM, saves `models/checkpoints/bilstm_emotion.pt`, and generates evaluation plots):
```bash
# Fast benchmark run
python ml/train_and_compare.py --mode quick --epochs 12

# Full GoEmotions training (+ optional DistilBERT fine-tuning)
python ml/train_and_compare.py --mode full --epochs 15 --train-transformer
```

### 3. Launch the Web Application
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Open **http://127.0.0.1:8000** in your browser.

### 4. Run Automated Tests
```bash
pytest -v
```

---

## Optional Integrations (.env)
Copy `.env.example` to `.env` to configure optional services:
- **Pretrained HuggingFace Transformers:** Set `ENABLE_HF_DOWNLOAD=true` to pull `j-hartmann/emotion-english-distilroberta-base` and `cardiffnlp/twitter-roberta-base-sentiment-latest`.
- **Firebase Realtime Database:** Set `FIREBASE_DB_URL` (and optional `FIREBASE_AUTH_TOKEN`) to mirror mood logs to Firebase.
- **Gemini LLM Response Decoder:** Set `GEMINI_API_KEY` to augment context-aware responses with Gemini while retaining full emotion/safety/wellness telemetry.
