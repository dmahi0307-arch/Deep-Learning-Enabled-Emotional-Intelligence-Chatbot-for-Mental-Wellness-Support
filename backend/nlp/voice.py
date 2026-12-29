"""Voice-to-Text audio transcription using local Whisper (transformers) + WAV PCM decoding."""

from __future__ import annotations

import base64
import io
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import settings


@dataclass(frozen=True)
class TranscriptionResult:
    """Structured speech-to-text output with audio diagnostics."""

    text: str
    duration_seconds: float
    sample_rate: int
    rms_level: float
    backend: str

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "duration_seconds": round(self.duration_seconds, 2),
            "sample_rate": self.sample_rate,
            "rms_level": round(self.rms_level, 5),
            "backend": self.backend,
        }


def decode_wav_bytes(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode PCM WAV bytes into a mono float32 waveform in [-1.0, 1.0]."""
    if not wav_bytes:
        raise ValueError("Audio payload is empty.")

    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except wave.Error:
        from scipy.io import wavfile

        sample_rate, arr = wavfile.read(io.BytesIO(wav_bytes))
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if np.issubdtype(arr.dtype, np.integer):
            max_val = float(np.iinfo(arr.dtype).max)
            audio = arr.astype(np.float32) / max_val
        else:
            audio = arr.astype(np.float32)
        return np.clip(audio, -1.0, 1.0), int(sample_rate)

    if sample_width == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return np.clip(audio, -1.0, 1.0), int(sample_rate)


def resample_to_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Resample mono float32 waveform to 16 kHz required by Whisper."""
    if sample_rate == 16000 or len(audio) == 0:
        return audio
    target_len = max(1, int(round(len(audio) * 16000 / sample_rate)))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


class VoiceTranscriber:
    """Offline-capable speech-to-text transcriber backed by Whisper tiny.en."""

    def __init__(self) -> None:
        self._processor: Any = None
        self._model: Any = None
        self._backend: str = "unavailable"
        self._attempted: bool = False

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._attempted:
            return False
        self._attempted = True

        local_dir: Path = settings.local_whisper_dir
        has_local = local_dir.exists() and (local_dir / "config.json").exists()
        model_ref = str(local_dir) if has_local else settings.hf_whisper_model

        try:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            self._processor = AutoProcessor.from_pretrained(
                model_ref,
                local_files_only=has_local or not settings.enable_hf_download,
            )
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_ref,
                local_files_only=has_local or not settings.enable_hf_download,
            )
            self._model.eval()
            self._backend = f"whisper-local:{local_dir.name}" if has_local else f"whisper:{settings.hf_whisper_model}"
            return True
        except Exception:
            self._processor = None
            self._model = None
            self._backend = "unavailable"
            return False

    @property
    def is_available(self) -> bool:
        local_dir: Path = settings.local_whisper_dir
        return (local_dir.exists() and (local_dir / "config.json").exists()) or self._model is not None

    def transcribe_base64_wav(self, audio_base64: str) -> TranscriptionResult:
        """Decode base64 WAV audio and transcribe English speech into text."""
        raw_b64 = audio_base64.split(",", 1)[-1].strip()
        try:
            wav_bytes = base64.b64decode(raw_b64, validate=True)
        except Exception as exc:
            raise ValueError("Invalid base64 audio payload.") from exc

        audio, sample_rate = decode_wav_bytes(wav_bytes)
        duration = len(audio) / float(max(1, sample_rate))
        if duration < 0.15:
            raise ValueError("Audio clip is too short (please speak for at least 0.5 seconds).")
        if duration > 90.0:
            raise ValueError("Audio clip exceeds 90-second limit.")

        rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
        if rms < 1e-4:
            return TranscriptionResult(
                text="",
                duration_seconds=duration,
                sample_rate=sample_rate,
                rms_level=rms,
                backend="silence-detected",
            )

        if not self._ensure_loaded():
            raise RuntimeError(
                "Offline speech model (openai/whisper-tiny.en) is not cached locally yet."
            )

        import torch

        audio_16k = resample_to_16k(audio, sample_rate)
        inputs = self._processor(audio_16k, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            predicted_ids = self._model.generate(
                inputs["input_features"],
                max_new_tokens=160,
            )
        text = self._processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
        return TranscriptionResult(
            text=text,
            duration_seconds=duration,
            sample_rate=sample_rate,
            rms_level=rms,
            backend=self._backend,
        )
