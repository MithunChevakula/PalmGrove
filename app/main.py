"""FastAPI application for the Palm Grove Resident Complaint Agent."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile

from app.agent import ComplaintAgent, LLMUnavailableError
from app.config import Settings, get_settings
from app.db import Database
from app.models import (
    ActionRecord,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    ResetResponse,
    VoiceResponse,
)
from app.rules import ComplaintService, redact_phone_numbers
from app.voice import (
    MAX_AUDIO_BYTES,
    MAX_DURATION_SECONDS,
    check_wav_duration_seconds,
    transcribe_audio,
)


class AppContainer:
    """Holds initialized database, service, and agent instances."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.db = Database(self.settings.db_path, self.settings.township_path)
        self.service = ComplaintService(self.db)
        self.agent = ComplaintAgent(self.settings, self.service)


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Application factory for production and tests."""
    container = AppContainer(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        container.db.init_if_needed()
        yield

    application = FastAPI(
        title="Palm Grove Resident Complaint Agent",
        description="AI complaint intake, status tracking, reopening, and feedback API for Palm Grove township.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.container = container

    def get_resident_id(
        x_resident_id: Optional[str] = Header(default=None, alias="X-Resident-Id"),
    ) -> str:
        if not x_resident_id or not x_resident_id.strip():
            raise HTTPException(
                status_code=401, detail="Missing X-Resident-Id header."
            )
        rid = x_resident_id.strip()
        if rid not in container.db.township.residents:
            raise HTTPException(
                status_code=401, detail=f"Unknown resident ID '{rid}'."
            )
        return rid

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        model_name = container.settings.llm_model or "unconfigured"
        return HealthResponse(status="ok", model=model_name)

    @application.post("/reset", response_model=ResetResponse)
    def reset() -> ResetResponse:
        count = container.db.reset()
        return ResetResponse(
            status="reset",
            complaints_loaded=count,
            as_of=container.db.township.as_of,
        )

    @application.post("/chat", response_model=ChatResponse)
    def chat(
        body: ChatRequest,
        resident_id: str = Depends(get_resident_id),
    ) -> ChatResponse:
        try:
            return container.agent.chat(resident_id, body.message)
        except LLMUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.post("/voice", response_model=VoiceResponse)
    async def voice(
        audio: UploadFile = File(...),
        resident_id: str = Depends(get_resident_id),
    ) -> VoiceResponse:
        audio_bytes = await audio.read()
        if not audio_bytes:
            raise HTTPException(status_code=422, detail="Audio file is empty.")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise HTTPException(
                status_code=422, detail="Audio file is too large (max 10 MB)."
            )

        wav_seconds = check_wav_duration_seconds(audio_bytes)
        if wav_seconds is not None and wav_seconds > MAX_DURATION_SECONDS:
            raise HTTPException(
                status_code=422,
                detail=f"Audio duration ({wav_seconds:.1f}s) exceeds 60 second limit.",
            )

        try:
            transcript = transcribe_audio(
                container.settings,
                audio_bytes,
                audio.filename or "voice.wav",
                audio.content_type or "audio/wav",
            )
        except LLMUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        safe_transcript = redact_phone_numbers(transcript)
        if len(safe_transcript) > 1000:
            raise HTTPException(
                status_code=422,
                detail="Transcribed message exceeds 1000 characters.",
            )

        try:
            chat_res = container.agent.chat(resident_id, safe_transcript)
        except LLMUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return VoiceResponse(
            transcript=safe_transcript,
            reply=chat_res.reply,
            tool_calls=chat_res.tool_calls,
            needs_human=chat_res.needs_human,
            model=chat_res.model,
            response_ms=chat_res.response_ms,
        )

    @application.get("/complaints/{complaint_id}")
    def get_complaint(
        complaint_id: str,
        resident_id: str = Depends(get_resident_id),
    ) -> dict[str, Any]:
        complaint = container.service.get_visible_complaint(resident_id, complaint_id)
        if not complaint:
            raise HTTPException(
                status_code=404, detail=f"Complaint {complaint_id} not found."
            )
        return complaint

    @application.get("/actions", response_model=list[ActionRecord])
    def list_actions(
        resident_id: str = Depends(get_resident_id),
    ) -> list[ActionRecord]:
        rows = container.db.list_actions(resident_id)
        return [ActionRecord(**row) for row in rows]

    return application


app = create_app()
