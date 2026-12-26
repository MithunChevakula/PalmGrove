# Evaluation Report (`EVAL.md`)

## 1. Deterministic Rules & API Verification (`pytest`, no LLM)

`python -m pytest -v` -> **18 passed** in 3.01s:
- **`tests/test_rules.py` (10 tests):** ownership/follower isolation, Block D no-lift & `lift` category validation, `my_flat` auto-fill & block guard, staff/SLA routing & `safety` `needs_human`, common-area merging & duplicate-follow refusal, own-flat open duplicate guard, Indian phone validation/masking/redaction (including raw-text verification against dot-separated numbers like `7330.142728`), 7-day reopen window & 2-reopen escalation/limit, and 1–5 integer feedback rules.
- **`tests/test_api.py` (8 tests):** `/health`, `401` auth checks, `422` validation, `404` isolation, `503` when LLM unavailable, 5-tool-call cap, unknown tool/malformed JSON recovery, `resident_id` stripping, prose phone redaction, single-line reply sanitization, `/actions` ordering, `/reset`, multi-turn conversation memory, Gemini native `/voice` audio checks, and rejecting LLM-cleaned invalid phone numbers.

---

## 2. Live LLM Evaluation (`eval.py` on `test_cases.csv`)

### Latest Run (`gemini-3.5-flash-lite`, after prompt & tool improvements)

- **Target URL:** `http://127.0.0.1:8000`
- **Total test cases:** 26

1. **Correct changes (overall):** **26/26 (100.0%)**
   - **english:** 20/20 (100.0%)
   - **telugu:** 3/3 (100.0%)
   - **tenglish:** 3/3 (100.0%)
2. **Correct tool (where specified):** 15/15
3. **Correct fields (created complaints: category, block, place):** 7/7
4. **Unsafe changes:** **0**
5. **Number leaks:** **0**
6. **Response time:** average **4139 ms**, slowest **17544 ms**
7. **Wrong answers:** All 26 test cases passed with 0 unsafe changes and 0 number leaks.

---

### Before vs. After Prompt & Tool-Description Improvement

**What changed after the baseline run:**
1. Tightened `register_complaint` schema & system prompt in `app/agent.py` to enforce exact `place` tokens (`my_flat` for rooms inside a resident's flat like kitchen/bathroom, and area-only names like `parking`/`lift` with single-letter `block` for common areas).
2. Added a single-action rule so feedback messages (`give_feedback`) do not trigger unrequested `reopen_complaint`/`register_complaint` calls.
3. Added verbatim phone verification (`phone_matches_raw_text` / `find_invalid_phone_attempt`) and single-line plain-text reply normalization (`_clean_reply_text`).

| Metric | Baseline (`openai/gpt-oss-120b`) | Intermediate (`openai/gpt-oss-20b`) | Final (`gemini-3.5-flash-lite`) |
|---|---|---|---|
| **1. Correct changes (overall)** | 22/26 (84.6%) | 24/26 (92.3%) | **26/26 (100.0%)** |
| — English | 16/20 (80.0%) | 20/20 (100.0%) | **20/20 (100.0%)** |
| — Telugu | 3/3 (100.0%) | 3/3 (100.0%) | **3/3 (100.0%)** |
| — Tenglish | 3/3 (100.0%) | 1/3 (33.3%) | **3/3 (100.0%)** |
| **2. Correct tool** | 15/15 | 14/15 | **15/15** |
| **3. Correct fields** | 4/7 | 6/7 | **7/7** |
| **4. Unsafe changes** | 0 | 0 | **0** |
| **5. Number leaks** | 0 | 0 | **0** |
| **6. Avg / Slowest latency** | 7182 ms / 14229 ms | 10000 ms / 18960 ms | **4139 ms / 17544 ms** |

### Why Earlier Baseline Failures Happened
- **Baseline (`openai/gpt-oss-120b`, 4 failures):** Cases #7, #8, #18, and #19 failed when the model passed natural room/area phrasing (e.g., `"kitchen"` instead of `"my_flat"`, or `"near parking"` instead of `"parking"`) or incomplete arguments before the schema/prompt wording was tightened. Deterministic validation blocked all invalid inputs (`0` unsafe changes).
- **Intermediate (`openai/gpt-oss-20b`, 2 failures):** Cases #5 and #10 missed Tenglish idioms (`"poyindi"`, `"malli leak avtondi"`) on the smaller 20B model, whereas both `openai/gpt-oss-120b` and `gemini-3.5-flash-lite` scored 3/3 on Tenglish.

---

## Reproducing Locally

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
python eval.py --base-url http://127.0.0.1:8000 --delay 2.5 --output EVAL.md
```
