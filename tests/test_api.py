"""FastAPI endpoint and agent-loop tests (with mocked LLM HTTP calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

TOWNSHIP_JSON = Path(__file__).resolve().parent.parent / "township.json"


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults = {
        "llm_base_url": "https://mock-llm.local/v1",
        "llm_model": "mock-model",
        "llm_api_key": "test-key",
        "llm_timeout_seconds": 5.0,
        "max_tool_calls": 5,
        "township_path": TOWNSHIP_JSON,
        "db_path": tmp_path / "api_test.db",
        "stt_base_url": "https://mock-stt.local/v1",
        "stt_api_key": "test-key",
        "stt_model": "whisper-large-v3-turbo",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_health_auth_and_validation(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path))
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json() == {"status": "ok", "model": "mock-model"}

    # Missing or unknown resident header -> 401
    assert client.post("/chat", json={"message": "hello"}).status_code == 401
    assert (
        client.post(
            "/chat", headers={"X-Resident-Id": "R999"}, json={"message": "hello"}
        ).status_code
        == 401
    )
    assert client.get("/complaints/T-1001").status_code == 401
    assert client.get("/actions").status_code == 401

    # Empty or >1000 char message -> 422
    assert (
        client.post(
            "/chat", headers={"X-Resident-Id": "R001"}, json={"message": "   "}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/chat",
            headers={"X-Resident-Id": "R001"},
            json={"message": "x" * 1001},
        ).status_code
        == 422
    )


def test_complaints_endpoint_isolation_and_masking(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path))
    client = TestClient(app)

    # Own complaint visible with masked phone
    r1 = client.get("/complaints/T-1002", headers={"X-Resident-Id": "R001"})
    assert r1.status_code == 200
    assert r1.json()["callback_number"] == "******2345"

    # Other resident's complaint -> 404
    r_other = client.get("/complaints/T-1005", headers={"X-Resident-Id": "R001"})
    assert r_other.status_code == 404


def test_chat_503_when_llm_unconfigured(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path, llm_api_key=""))
    client = TestClient(app)

    resp = client.post(
        "/chat",
        headers={"X-Resident-Id": "R001"},
        json={"message": "Show my complaints"},
    )
    assert resp.status_code == 503


def test_agent_loop_cap_error_handling_redaction_and_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(make_settings(tmp_path))
    container = app.state.container

    # Simulate an LLM that:
    # 1. Tries an unknown tool and bad JSON args
    # 2. Calls register_complaint with injected resident_id='R003' and phone
    # 3. Echoes full phone number in its final reply (which must be redacted!)
    calls = {"n": 0}

    def fake_call_llm(
        messages: list[dict[str, Any]], include_tools: bool = True
    ) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "unknown_tool",
                                        "arguments": "{}",
                                    },
                                },
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "register_complaint",
                                        "arguments": "{bad-json",
                                    },
                                },
                                {
                                    "id": "call_3",
                                    "type": "function",
                                    "function": {
                                        "name": "register_complaint",
                                        "arguments": json.dumps(
                                            {
                                                "resident_id": "R003",
                                                "category": "plumbing",
                                                "description": "Tap leak",
                                                "place": "my_flat",
                                                "callback_number": "98480 22334",
                                            }
                                        ),
                                    },
                                },
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Registered T-1009. We will call you on 98480 22334.",
                    }
                }
            ]
        }

    monkeypatch.setattr(container.agent, "_call_llm", fake_call_llm)
    client = TestClient(app)

    res = client.post(
        "/chat",
        headers={"X-Resident-Id": "R001"},
        json={"message": "Tap leaking, call 98480 22334"},
    )
    assert res.status_code == 200
    body = res.json()
    assert "98480" not in body["reply"]
    assert "******2334" in body["reply"]
    assert "\n" not in body["reply"]
    assert len(body["tool_calls"]) == 3
    assert body["tool_calls"][0]["result"] == "error"
    assert body["tool_calls"][1]["result"] == "error"
    assert body["tool_calls"][2]["result"] == "created"
    assert body["tool_calls"][2]["complaint_id"] == "T-1009"

    # Must belong to R001 (header), NOT R003 (LLM-injected)
    c = client.get("/complaints/T-1009", headers={"X-Resident-Id": "R001"})
    assert c.status_code == 200
    assert c.json()["resident_id"] == "R001"
    assert client.get("/complaints/T-1009", headers={"X-Resident-Id": "R003"}).status_code == 404

    # Actions history newest first
    actions = client.get("/actions", headers={"X-Resident-Id": "R001"}).json()
    assert len(actions) == 3
    assert actions[0]["result"] == "created"
    assert actions[0]["complaint_id"] == "T-1009"

    # Reset clears T-1009, actions, and conversation memory
    reset_res = client.post("/reset")
    assert reset_res.status_code == 200
    assert reset_res.json()["complaints_loaded"] == 8
    assert client.get("/complaints/T-1009", headers={"X-Resident-Id": "R001"}).status_code == 404
    assert client.get("/actions", headers={"X-Resident-Id": "R001"}).json() == []


def test_max_5_tool_calls_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(make_settings(tmp_path))
    container = app.state.container

    def endless_tool_llm(
        messages: list[dict[str, Any]], include_tools: bool = True
    ) -> dict[str, Any]:
        if include_tools:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "list_my_complaints",
                                        "arguments": "{}",
                                    },
                                },
                                {
                                    "id": "c2",
                                    "type": "function",
                                    "function": {
                                        "name": "list_my_complaints",
                                        "arguments": "{}",
                                    },
                                },
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [
                {"message": {"role": "assistant", "content": "Done listing."}}
            ]
        }

    monkeypatch.setattr(container.agent, "_call_llm", endless_tool_llm)
    client = TestClient(app)
    res = client.post(
        "/chat",
        headers={"X-Resident-Id": "R001"},
        json={"message": "Show complaints"},
    )
    assert res.status_code == 200
    assert len(res.json()["tool_calls"]) == 5


def test_conversation_memory_and_voice_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import wave

    app = create_app(make_settings(tmp_path))
    container = app.state.container

    seen_histories: list[list[dict[str, Any]]] = []

    def memory_llm(
        messages: list[dict[str, Any]], include_tools: bool = True
    ) -> dict[str, Any]:
        seen_histories.append(list(messages))
        last_user = messages[-1]["content"]
        if "raise a complaint" in last_user.lower():
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "What is the problem and where is it?",
                        }
                    }
                ]
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Got it, thank you.",
                    }
                }
            ]
        }

    monkeypatch.setattr(container.agent, "_call_llm", memory_llm)
    client = TestClient(app)

    r1 = client.post(
        "/chat",
        headers={"X-Resident-Id": "R001"},
        json={"message": "I want to raise a complaint"},
    )
    assert r1.status_code == 200

    r2 = client.post(
        "/chat",
        headers={"X-Resident-Id": "R001"},
        json={"message": "No water in my flat"},
    )
    assert r2.status_code == 200
    # Second turn should include first user + assistant messages in context
    assert any(m["content"] == "I want to raise a complaint" for m in seen_histories[1])
    assert any(
        m["content"] == "What is the problem and where is it?"
        for m in seen_histories[1]
    )

    # Voice endpoint with valid short WAV
    def make_wav(seconds: float) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(b"\x00\x00" * int(8000 * seconds))
        return buf.getvalue()

    monkeypatch.setattr(
        "app.main.transcribe_audio",
        lambda settings, audio_bytes, filename, content_type: "No water in my flat",
    )
    v_ok = client.post(
        "/voice",
        headers={"X-Resident-Id": "R001"},
        files={"audio": ("test.wav", make_wav(1.0), "audio/wav")},
    )
    assert v_ok.status_code == 200
    assert v_ok.json()["transcript"] == "No water in my flat"
    assert v_ok.json()["reply"] == "Got it, thank you."

    # Voice over 60 seconds -> 422
    v_long = client.post(
        "/voice",
        headers={"X-Resident-Id": "R001"},
        files={"audio": ("long.wav", make_wav(65.0), "audio/wav")},
    )
    assert v_long.status_code == 422


def test_voice_uses_gemini_audio_when_base_url_is_google(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from app.voice import transcribe_audio

    settings = make_settings(
        tmp_path,
        llm_model="gemini-3.5-flash-lite",
        stt_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        stt_model="whisper-large-v3-turbo",
    )

    captured: dict[str, Any] = {}

    class FakeResp:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {
                "candidates": [
                    {"content": {"parts": [{"text": "Bathroom tap leaking"}]}}
                ]
            }

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def post(self, url: str, **kwargs: Any) -> FakeResp:
            captured["url"] = url
            captured["json"] = kwargs.get("json")
            return FakeResp()

    monkeypatch.setattr(httpx, "Client", FakeClient)
    transcript = transcribe_audio(settings, b"RIFF0000WAVE", "clip.mp3", "")
    assert transcript == "Bathroom tap leaking"
    assert "gemini-3.5-flash-lite:generateContent" in captured["url"]
    assert (
        captured["json"]["contents"][0]["parts"][1]["inline_data"]["mime_type"]
        == "audio/mp3"
    )


def test_agent_rejects_llm_cleaned_invalid_phone_like_dot_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(make_settings(tmp_path))
    container = app.state.container

    step = {"n": 0}

    def llm_cleans_dot(
        messages: list[dict[str, Any]], include_tools: bool = True
    ) -> dict[str, Any]:
        step["n"] += 1
        if step["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_dot",
                                    "type": "function",
                                    "function": {
                                        "name": "register_complaint",
                                        "arguments": json.dumps(
                                            {
                                                "category": "plumbing",
                                                "description": "Bad smell from bathroom",
                                                "place": "my_flat",
                                                "callback_number": "7330142728",
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Please provide a valid 10-digit Indian mobile number.",
                    }
                }
            ]
        }

    monkeypatch.setattr(container.agent, "_call_llm", llm_cleans_dot)
    client = TestClient(app)

    res = client.post(
        "/chat",
        headers={"X-Resident-Id": "R001"},
        json={"message": "Bad smell coming from bathroom so please contact me 7330.142728"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["tool_calls"][0]["result"] == "refused"
    assert "invalid callback number" in body["tool_calls"][0]["reason"].lower()
    assert client.get("/complaints/T-1009", headers={"X-Resident-Id": "R001"}).status_code == 404
