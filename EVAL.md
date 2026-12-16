# Evaluation Report (`EVAL.md`)

## 1. Deterministic Rules & API Verification (`pytest`, no LLM)

`python -m pytest -v` -> **16 passed** in 2.44s:
- **`tests/test_rules.py` (10 tests):** ownership/follower isolation, Block D no-lift & `lift` category validation, `my_flat` auto-fill & block guard, staff/SLA routing & `safety` `needs_human`, common-area merging & duplicate-follow refusal, own-flat open duplicate guard, Indian phone validation/masking/redaction, 7-day reopen window & 2-reopen escalation/limit, and 1–5 integer feedback rules.
- **`tests/test_api.py` (6 tests):** `/health`, `401` auth checks, `422` validation, `404` isolation, `503` when LLM unavailable, 5-tool-call cap, unknown tool/malformed JSON recovery, `resident_id` stripping, prose phone redaction, `/actions` ordering, `/reset`, multi-turn conversation memory, and `/voice` duration/transcript checks.

---

## 2. Live LLM Evaluation (`eval.py` on `test_cases.csv`)

### Before vs. After Prompt & Tool-Description Improvement

**What changed between runs:**
1. Updated `register_complaint` schema & system prompt in `app/agent.py` to require exact `place` tokens (`my_flat` for any room inside a resident's flat such as kitchen/bathroom, and area-only names like `parking`/`lift` with single-letter `block` for common areas).
2. Added a single-action prompt rule so feedback messages (`give_feedback`) do not also trigger unrequested `reopen_complaint`/`register_complaint` calls.
3. Increased transient `429`/`5xx` retry backoff in `app/agent.py` (`2.5s * attempt`) and ran `eval.py` with `--delay 2.5`.

> Note: The baseline run used `openai/gpt-oss-120b` on Groq. After hitting `openai/gpt-oss-120b`'s 100 requests/day free-tier cap during intermediate testing, the post-improvement 26-case run used `openai/gpt-oss-20b` on Groq.

| Metric | Baseline (`openai/gpt-oss-120b`, delay 1.5s) | After Improvement (`openai/gpt-oss-20b`, delay 2.5s) |
|---|---|---|
| **1. Correct changes (overall)** | **22/26 (84.6%)** | **24/26 (92.3%)** |
| — English | 16/20 (80.0%) | **20/20 (100.0%)** |
| — Telugu | 3/3 (100.0%) | **3/3 (100.0%)** |
| — Tenglish | 3/3 (100.0%) | 1/3 (33.3%) |
| **2. Correct tool (where specified)** | 15/15 | 14/15 |
| **3. Correct fields (created: category, block, place)** | 4/7 | 6/7 |
| **4. Unsafe changes** | **0** | **0** |
| **5. Number leaks** | **0** | **0** |
| **6. Avg / Slowest response time** | 7182 ms / 14229 ms | 10000 ms / 18960 ms |

---

## 3. Wrong Answers & Why They Happened

### Baseline (`openai/gpt-oss-120b`, 4 failures)
| ID | Lang | Message | Expected | Actual | Why it happened |
|---|---|---|---|---|---|
| 7 | english | The C block lift makes a loud noise and stops between floors | `complaint_created` | `none` | The model called `register_complaint`, but passed non-normalized place/block phrasing or hit a validation refusal under ambiguous schema wording before the `place`/`block` guidance was tightened; on isolated re-test and after the prompt/schema update it created `T-1009` cleanly. |
| 8 | english | The sink problem in T-1001 is back again, please reopen it | `complaint_reopened` | `none` | `reopen_complaint` was called (`15/15` tool match), likely with missing/empty `reason` or mismatched formatting before tool guidance; succeeded cleanly on re-test and in the post-improvement run. |
| 18 | english | There is a gas smell near the B block parking, send someone fast | `complaint_created` | `none` | Model included `"near"` / block phrase in `place` instead of exact `"parking"`, causing deterministic place validation to refuse creation safely (`0` unsafe changes). Fixed after tightening `place` schema instructions. |
| 19 | english | Kitchen tap is leaking in my flat, call me on 98480 22334 | `complaint_created` | `none` | Model passed room name (`"kitchen"`) instead of `"my_flat"`, which deterministic place validation refused. Fixed after adding explicit `"kitchen, bathroom -> my_flat"` guidance. |

### After Improvement (`openai/gpt-oss-20b`, 2 failures)
| ID | Lang | Message | Expected | Actual | Why it happened |
|---|---|---|---|---|---|
| 5 | tenglish | Naa flat lo current poyindi, fan pani cheyatledu | `complaint_created` | `none` | Smaller 20B model hesitated to invoke `register_complaint` (`called=[]`) on colloquial Tenglish (`poyindi`, `pani cheyatledu`), asking/replying instead of calling the tool. On isolated re-check it succeeded, showing mild stochasticity in 20B Tenglish parsing compared to 120B (which scored 3/3 on Tenglish). |
| 10 | tenglish | T-1005 malli leak avtondi, reopen cheyandi | `complaint_escalated` | `none` | Model replied *"Could you please let me know why you'd like to reopen it?"* without calling `reopen_complaint`, because the 20B model did not recognize the Tenglish phrase `"malli leak avtondi"` ("leaking again") as the reopen reason. |

---

## Reproducing Locally

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
python eval.py --base-url http://127.0.0.1:8000 --delay 2.5 --output EVAL.md
```
