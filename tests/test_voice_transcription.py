"""Tests for WAV decoding, resampling, Whisper voice transcription, and /api/voice/transcribe."""

from __future__ import annotations

import base64
import io
import math
import struct
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import settings
from backend.main import create_app
from backend.nlp.voice import VoiceTranscriber, decode_wav_bytes, resample_to_16k


def _make_wav_bytes(
    *,
    sample_rate: int = 16000,
    duration_sec: float = 1.0,
    amplitude: int = 4000,
    freq_hz: float = 440.0,
    channels: int = 1,
) -> bytes:
    num_frames = int(sample_rate * duration_sec)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_frames):
            val = int(amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
            for _ in range(channels):
                frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def test_decode_and_resample_stereo_wav() -> None:
    wav_bytes = _make_wav_bytes(sample_rate=44100, duration_sec=0.5, amplitude=5000, channels=2)
    audio, sr = decode_wav_bytes(wav_bytes)
    assert sr == 44100
    assert audio.ndim == 1
    assert len(audio) == 22050
    res = resample_to_16k(audio, sr)
    assert len(res) == 8000


def test_voice_transcriber_validation_and_silence() -> None:
    vt = VoiceTranscriber()
    with pytest.raises(ValueError):
        vt.transcribe_base64_wav("not-valid-base64!!!")

    short_wav = base64.b64encode(_make_wav_bytes(duration_sec=0.05)).decode("ascii")
    with pytest.raises(ValueError):
        vt.transcribe_base64_wav(short_wav)

    silent_wav = base64.b64encode(_make_wav_bytes(duration_sec=0.8, amplitude=0)).decode("ascii")
    res = vt.transcribe_base64_wav(silent_wav)
    assert res.text == ""
    assert res.backend == "silence-detected"


def test_voice_transcribe_endpoint_and_whisper_pipeline(tmp_path: Path) -> None:
    client = TestClient(create_app(db_path=tmp_path / "voice_test.db"))
    health = client.get("/api/health").json()
    assert health["voice_transcriber_ready"] is settings.local_whisper_dir.exists()

    bad = client.post("/api/voice/transcribe", json={"audio_base64": "invalid-base64-payload"})
    assert bad.status_code == 422

    # Silent WAV returns 200 cleanly with empty text & silence-detected backend
    silent_b64 = base64.b64encode(_make_wav_bytes(duration_sec=0.8, amplitude=0)).decode("ascii")
    sil_res = client.post("/api/voice/transcribe", json={"audio_base64": silent_b64})
    assert sil_res.status_code == 200
    assert sil_res.json()["backend"] == "silence-detected"

    # Audible WAV exercises real Whisper model inference if cached
    if settings.local_whisper_dir.exists():
        tone_b64 = base64.b64encode(_make_wav_bytes(duration_sec=1.0, amplitude=6000)).decode("ascii")
        res = client.post("/api/voice/transcribe", json={"audio_base64": tone_b64})
        assert res.status_code == 200
        body = res.json()
        assert body["backend"].startswith("whisper")
        assert body["duration_seconds"] >= 0.9
        assert body["rms_level"] > 0.05
