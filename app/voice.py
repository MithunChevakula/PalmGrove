"""Speech-to-text helper for POST /voice (Gemini audio input or OpenAI-compatible Whisper)."""

from __future__ import annotations

import base64
import io
import mimetypes
import wave
from typing import Optional

import httpx

from app.agent import LLMUnavailableError
from app.config import Settings

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_DURATION_SECONDS = 60.0

_EXT_MIME_FALLBACK = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".mpeg": "audio/mp3",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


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


def _resolve_audio_mime(filename: str, content_type: str) -> str:
    """Resolve an audio MIME type suitable for Gemini / Whisper uploads."""
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct.startswith("audio/") and ct != "audio/octet-stream":
        return ct
    lower = (filename or "").lower()
    for ext, mime in _EXT_MIME_FALLBACK.items():
        if lower.endswith(ext):
            return mime
    guessed, _ = mimetypes.guess_type(filename or "")
    if guessed and guessed.startswith("audio/"):
        return guessed
    return "audio/wav"


def _transcribe_with_gemini(
    settings: Settings,
    audio_bytes: bytes,
    filename: str,
    content_type: str,
) -> str:
    """Transcribe audio using Gemini's native generateContent multimodal audio input."""
    model = (
        settings.stt_model
        if settings.stt_model.startswith("gemini")
        else settings.llm_model
    )
    if not model:
        raise LLMUnavailableError("Gemini speech-to-text model is not configured.")

    mime_type = _resolve_audio_mime(filename, content_type)
    b64_audio = base64.b64encode(audio_bytes).decode("ascii")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={settings.stt_api_key}"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            "Transcribe this resident audio accurately. "
                            "It may be in English, Telugu, or Tenglish. "
                            "Return ONLY the spoken transcript text with no commentary."
                        )
                    },
                    {"inline_data": {"mime_type": mime_type, "data": b64_audio}},
                ]
            }
        ]
    }

    try:
        with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
            resp = client.post(url, json=payload)
        if resp.status_code >= 400:
            raise LLMUnavailableError(
                f"Speech-to-text service returned HTTP {resp.status_code}."
            )
        data = resp.json()
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text = " ".join(
            str(p.get("text") or "").strip() for p in parts if p.get("text")
        ).strip()
        if not text:
            raise ValueError("Transcribed audio was empty.")
        return text
    except httpx.RequestError as exc:
        raise LLMUnavailableError(f"Could not reach speech-to-text service: {exc}") from exc
    except ValueError as exc:
        raise LLMUnavailableError(f"Invalid response from speech-to-text service: {exc}") from exc


def transcribe_audio(
    settings: Settings,
    audio_bytes: bytes,
    filename: str,
    content_type: str,
) -> str:
    """Transcribe short audio via Gemini audio input or OpenAI-compatible Whisper."""
    if not settings.stt_base_url or not settings.stt_api_key:
        raise LLMUnavailableError(
            "Speech-to-text is not configured (missing STT_BASE_URL/LLM_BASE_URL or API key)."
        )

    if "generativelanguage.googleapis.com" in settings.stt_base_url:
        return _transcribe_with_gemini(settings, audio_bytes, filename, content_type)

    if not settings.stt_model:
        raise LLMUnavailableError("Speech-to-text model (STT_MODEL) is not configured.")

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
