# Palm Grove Resident Complaint Agent

An AI-powered complaint intake, tracking, reopening, and feedback API for the **Palm Grove** housing township supporting **English, Telugu, and Tenglish**.

**Core principle:** *The LLM understands; the Python backend decides.* The model interprets resident messages and selects tools, while all business rules, ownership checks, staff routing, priorities, SLAs, duplicate merging, reopen windows, and phone masking are enforced deterministically in code.

---

## Architecture: Message to Reply

```
Resident Request (X-Resident-Id + message / audio)
        │
        ▼
FastAPI (app/main.py)
  ├─ Auth check: X-Resident-Id must exist in township.json (else 401)
  ├─ Input validation: non-empty, <= 1000 chars (else 422)
  └─ (Optional /voice): STT via OpenAI-compatible Whisper -> transcript
        │
        ▼
Agent Loop (app/agent.py)  [max 5 tool calls / turn]
  ├─ Loads recent per-resident conversation history from SQLite
  ├─ Calls OpenAI-compatible LLM (LLM_BASE_URL / LLM_MODEL)
  └─ Dispatches tool calls (strips any LLM-supplied resident_id)
        │
        ▼
Deterministic Rules Engine (app/rules.py) + SQLite (app/db.py)
  ├─ list_my_complaints / get_complaint (owner/follower isolation)
  ├─ register_complaint (place/block check, deduplication/merge, SLA, staff)
  ├─ reopen_complaint (resolved only, <= 7 days from as_of, max 2 reopens)
  ├─ give_feedback (resolved/closed only, once, integer 1-5)
  └─ Logs action history + masks/redacts Indian mobile numbers (******XXXX)
        │
        ▼
JSON Response (reply, tool_calls, needs_human, model, response_ms)
```

---

## Local Setup

1. **Create and activate a virtual environment (optional) & install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in a free-tier OpenAI-compatible provider (e.g., Groq, OpenRouter `:free`, Gemini OpenAI endpoint, Cerebras, or Hugging Face Inference):
   ```bash
   cp .env.example .env
   ```
   Example (Google AI Studio free tier + optional Groq Whisper for `/voice`):
   ```env
   LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
   LLM_MODEL=gemini-3.5-flash-lite
   LLM_API_KEY=your_gemini_key_here
   STT_BASE_URL=https://api.groq.com/openai/v1
   STT_MODEL=whisper-large-v3-turbo
   STT_API_KEY=your_groq_key_here
   ```

3. **Run unit & API tests (no LLM key required):**
   ```bash
   python -m pytest -v
   ```

4. **Start the server:**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
   Open interactive Swagger docs at `http://127.0.0.1:8000/docs`.

5. **Run the 26-case evaluation script:**
   ```bash
   python eval.py --base-url http://127.0.0.1:8000 --delay 2.0 --output EVAL.md
   ```

---

## Deployment (Render Free Web Service)

This repo includes both `render.yaml` and a `Dockerfile`.

1. Push this repository to a public GitHub repo (**never commit `.env` or API keys**).
2. On [Render](https://render.com), create a **New Web Service** connected to your GitHub repo (or use Blueprint with `render.yaml`).
3. Configure:
   - **Runtime:** Python 3 (or Docker using `Dockerfile`)
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Environment Variables:** `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` (and optional `STT_BASE_URL`, `STT_API_KEY`, `STT_MODEL` for `/voice`)
4. On startup, the app automatically initializes SQLite and seeds `township.json` if empty. `POST /reset` resets all complaints, actions, and conversation memory back to `township.json`.

---

## Endpoints

| Method & Path | Auth Header | Description |
|---|---|---|
| `GET /health` | None | Returns `{"status": "ok", "model": "..."}` |
| `POST /reset` | Optional | Resets SQLite DB and clears history from `township.json` |
| `POST /chat` | `X-Resident-Id` | Runs the AI complaint agent (`{"message": "..."}`) |
| `POST /voice` | `X-Resident-Id` | Bonus: transcribes <60s audio (`audio` file) and runs the agent |
| `GET /complaints/{id}` | `X-Resident-Id` | Returns one visible complaint (phone masked) or `404` |
| `GET /actions` | `X-Resident-Id` | Returns resident's action history, newest first |

---

## Known Limitations

- **Ephemeral SQLite on free hosts:** On Render's free tier, local disk resets when the instance restarts or spins down; `app/db.py` automatically re-seeds `township.json` on startup, which suits demo/testing workflows but not persistent production storage without an external database.
- **Free-tier LLM rate limits & tool-calling variance:** Smaller free models may occasionally hesitate on Telugu/Tenglish idioms or hit per-minute rate limits (`429`); `eval.py` includes `--delay` and retry handling, and `app/agent.py` retries transient `429`/`5xx` errors before returning `503`.
- **Voice transcription (`POST /voice`):** Requires an OpenAI-compatible `/audio/transcriptions` provider (such as Groq `whisper-large-v3-turbo`); duration checking parses WAV headers locally and relies on size limits (10 MB) for compressed formats like MP3/OGG.
- **Time anchor (`as_of`):** All SLA deadlines and the 7-day reopen window use `as_of` from `township.json` by specification so test cases remain deterministic.
