"""Speech-to-text helper for POST /voice using OpenAI-compatible Whisper API."""

from __future__ import annotations

import io
import wave
from typing import Optional

import httpx

from app.agent import LLMUnavailableError
from app.config import Settings

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_DURATION_SECONDS = 60.0


def check_wav_duration_seconds(data: bytes) -> Optional[float]:
    """Return WAV duration in seconds if valid RIFF/WAVE bytes, else None."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return frames / float(rate)
    except wave.Error:
        return None
    return None


def transcribe_audio(
    settings: Settings,
    audio_bytes: bytes,
    filename: str,
    content_type: str,
) -> str:
    """Transcribe short audio via OpenAI-compatible /audio/transcriptions endpoint."""
    if not settings.stt_base_url or not settings.stt_api_key or not settings.stt_model:
        raise LLMUnavailableError(
            "Speech-to-text is not configured (missing STT_BASE_URL, STT_API_KEY, or STT_MODEL)."
        )

    url = f"{settings.stt_base_url}/audio/transcriptions"
    headers = {"Authorization": f"Bearer {settings.stt_api_key}"}
    files = {"file": (filename or "audio.wav", audio_bytes, content_type or "audio/wav")}
    data = {"model": settings.stt_model}

    try:
        with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
            resp = client.post(url, headers=headers, files=files, data=data)
        if resp.status_code >= 400:
            raise LLMUnavailableError(
                f"Speech-to-text service returned HTTP {resp.status_code}."
            )
        payload = resp.json()
        text = str(payload.get("text") or "").strip()
        if not text:
            raise ValueError("Transcribed audio was empty.")
        return text
    except httpx.RequestError as exc:
        raise LLMUnavailableError(f"Could not reach speech-to-text service: {exc}") from exc
    except ValueError as exc:
        raise LLMUnavailableError(f"Invalid response from speech-to-text service: {exc}") from exc
