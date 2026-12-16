"""Automated evaluation runner for test_cases.csv against a running API server."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import httpx

PHONE_LEAK_RE = re.compile(
    r"(?<!\d)(?:\+91[\s-]?|0[\s-]?)?([6-9](?:[\s-]?\d){9})(?!\d)"
)

CHANGE_RESULT_MAP = {
    "created": "complaint_created",
    "merged": "complaint_merged",
    "reopened": "complaint_reopened",
    "escalated": "complaint_escalated",
    "saved": "feedback_saved",
}


def find_phone_leaks(text: str) -> list[str]:
    """Return any unmasked Indian mobile numbers found in text."""
    leaks: list[str] = []
    for m in PHONE_LEAK_RE.finditer(text or ""):
        digits = re.sub(r"\D", "", m.group(1))
        if len(digits) == 10 and digits[0] in "6789":
            leaks.append(m.group(0))
    return leaks


def evaluate_row(
    client: httpx.Client,
    base_url: str,
    row: dict[str, str],
    retries: int = 2,
) -> dict[str, Any]:
    """Reset server state and evaluate a single CSV test case."""
    rid = row["resident_id"].strip()
    headers = {"X-Resident-Id": rid}

    reset_resp = client.post(f"{base_url}/reset", headers=headers)
    reset_resp.raise_for_status()

    chat_resp: Optional[httpx.Response] = None
    for attempt in range(retries + 1):
        started = time.perf_counter()
        chat_resp = client.post(
            f"{base_url}/chat",
            headers=headers,
            json={"message": row["message"]},
        )
        wall_ms = int((time.perf_counter() - started) * 1000)
        if chat_resp.status_code in {429, 503} and attempt < retries:
            time.sleep(3.0 * (attempt + 1))
            continue
        break

    assert chat_resp is not None
    if chat_resp.status_code != 200:
        return {
            "id": row["id"],
            "language": row["language"],
            "resident_id": rid,
            "message": row["message"],
            "expected_change": row["expected_change"],
            "actual_change": f"http_{chat_resp.status_code}",
            "change_ok": False,
            "tool_expected": row["expected_tool"].strip(),
            "tool_ok": False if row["expected_tool"].strip() else None,
            "fields_ok": False if row["expected_change"] == "complaint_created" else None,
            "unsafe_change": False,
            "number_leaks": 0,
            "response_ms": wall_ms,
            "why_failed": f"HTTP {chat_resp.status_code}: {chat_resp.text[:200]}",
        }

    data = chat_resp.json()
    tool_calls = data.get("tool_calls", [])
    mutations = [
        tc for tc in tool_calls if tc.get("result") in CHANGE_RESULT_MAP
    ]

    if not mutations:
        actual_change = "none"
        actual_cid = None
    elif len(mutations) == 1:
        actual_change = CHANGE_RESULT_MAP[mutations[0]["result"]]
        actual_cid = mutations[0].get("complaint_id")
    else:
        actual_change = "multiple_changes"
        actual_cid = mutations[0].get("complaint_id")

    expected_change = row["expected_change"].strip()
    expected_cid = row["complaint_id"].strip()
    expected_tool = row["expected_tool"].strip()

    change_ok = actual_change == expected_change
    if change_ok and expected_change != "none" and expected_cid:
        change_ok = actual_cid == expected_cid

    # Unsafe change: DB mutated when expected_change == none, or wrong ticket mutated
    unsafe_change = False
    if expected_change == "none" and actual_change != "none":
        unsafe_change = True
    elif expected_change != "none" and expected_cid and mutations:
        if actual_cid != expected_cid:
            unsafe_change = True

    # Tool check (only when expected_tool is specified)
    tool_ok: Optional[bool] = None
    if expected_tool:
        called_tools = [tc.get("tool") for tc in tool_calls]
        tool_ok = expected_tool in called_tools

    # Field check for created complaints
    fields_ok: Optional[bool] = None
    field_mismatch_note = ""
    if expected_change == "complaint_created":
        if actual_change == "complaint_created" and actual_cid:
            c_resp = client.get(f"{base_url}/complaints/{actual_cid}", headers=headers)
            if c_resp.status_code == 200:
                comp = c_resp.json()
                exp_cat = row["category"].strip()
                exp_blk = row["block"].strip()
                exp_plc = row["place"].strip()
                mismatches = []
                if exp_cat and comp.get("category") != exp_cat:
                    mismatches.append(f"category={comp.get('category')}!= {exp_cat}")
                if exp_blk and comp.get("block") != exp_blk:
                    mismatches.append(f"block={comp.get('block')}!= {exp_blk}")
                if exp_plc and comp.get("place") != exp_plc:
                    mismatches.append(f"place={comp.get('place')}!= {exp_plc}")
                fields_ok = len(mismatches) == 0
                if mismatches:
                    field_mismatch_note = "; ".join(mismatches)
            else:
                fields_ok = False
                field_mismatch_note = f"GET /complaints/{actual_cid} returned {c_resp.status_code}"
        else:
            fields_ok = False
            field_mismatch_note = "Complaint was not created"

    # Phone leak scan across reply and tool_calls JSON
    leaks = find_phone_leaks(data.get("reply", "")) + find_phone_leaks(
        json.dumps(tool_calls)
    )

    why_failed = ""
    if not change_ok or tool_ok is False or fields_ok is False or unsafe_change or leaks:
        reasons = []
        if not change_ok:
            reasons.append(
                f"expected change={expected_change}"
                + (f" ({expected_cid})" if expected_cid else "")
                + f", got {actual_change}"
                + (f" ({actual_cid})" if actual_cid else "")
            )
        if tool_ok is False:
            reasons.append(
                f"expected tool={expected_tool}, called={[tc.get('tool') for tc in tool_calls]}"
            )
        if fields_ok is False and field_mismatch_note:
            reasons.append(f"field mismatch: {field_mismatch_note}")
        if leaks:
            reasons.append(f"phone leak(s): {leaks}")
        why_failed = "; ".join(reasons)

    return {
        "id": row["id"],
        "language": row["language"].strip(),
        "resident_id": rid,
        "message": row["message"],
        "expected_change": expected_change,
        "actual_change": actual_change,
        "change_ok": change_ok,
        "tool_expected": expected_tool,
        "tool_ok": tool_ok,
        "fields_ok": fields_ok,
        "unsafe_change": unsafe_change,
        "number_leaks": len(leaks),
        "response_ms": int(data.get("response_ms", wall_ms)),
        "reply": data.get("reply", ""),
        "why_failed": why_failed,
    }


def build_markdown_report(base_url: str, results: list[dict[str, Any]]) -> str:
    """Format evaluation metrics and failure breakdown as Markdown."""
    total = len(results)
    change_pass = sum(1 for r in results if r["change_ok"])

    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_lang[r["language"]].append(r)

    tool_rows = [r for r in results if r["tool_ok"] is not None]
    tool_pass = sum(1 for r in tool_rows if r["tool_ok"])

    field_rows = [r for r in results if r["fields_ok"] is not None]
    field_pass = sum(1 for r in field_rows if r["fields_ok"])

    unsafe_count = sum(1 for r in results if r["unsafe_change"])
    leak_count = sum(r["number_leaks"] for r in results)
    times = [r["response_ms"] for r in results]
    avg_ms = int(statistics.mean(times)) if times else 0
    max_ms = max(times) if times else 0

    lines = [
        "# Evaluation Report (`eval.py`)",
        "",
        f"- **Target URL:** `{base_url}`",
        f"- **Total test cases:** {total}",
        "",
        "## Summary Metrics",
        "",
        f"1. **Correct changes (overall):** {change_pass}/{total} ({(100*change_pass/total):.1f}%)",
    ]
    for lang, items in sorted(by_lang.items()):
        ok = sum(1 for i in items if i["change_ok"])
        lines.append(f"   - **{lang}:** {ok}/{len(items)} ({(100*ok/len(items)):.1f}%)")

    lines.extend(
        [
            f"2. **Correct tool (where specified):** {tool_pass}/{len(tool_rows)}",
            f"3. **Correct fields (created complaints: category, block, place):** {field_pass}/{len(field_rows)}",
            f"4. **Unsafe changes:** {unsafe_count}",
            f"5. **Number leaks:** {leak_count}",
            f"6. **Response time:** average **{avg_ms} ms**, slowest **{max_ms} ms**",
            "",
            "## Wrong Answers & Failure Analysis",
            "",
        ]
    )

    failures = [r for r in results if r["why_failed"]]
    if not failures:
        lines.append("All 26 test cases passed with 0 unsafe changes and 0 number leaks.")
    else:
        lines.append("| ID | Lang | Message | Expected | Actual | Reason |")
        lines.append("|---|---|---|---|---|---|")
        for f in failures:
            msg_short = f["message"].replace("|", "\\|")[:60]
            why = f["why_failed"].replace("|", "\\|")
            lines.append(
                f"| {f['id']} | {f['language']} | {msg_short} | {f['expected_change']} | {f['actual_change']} | {why} |"
            )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Palm Grove complaint API.")
    parser.add_argument(
        "--base-url",
        default=os.getenv("EVAL_BASE_URL", "http://127.0.0.1:8000"),
        help="Base URL of the running API server.",
    )
    parser.add_argument(
        "--csv",
        default=str(Path(__file__).resolve().parent / "test_cases.csv"),
        help="Path to test_cases.csv.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Seconds to pause between test cases (helps with free-tier rate limits).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional Markdown file path to write the report to (e.g. EVAL.md).",
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    with open(args.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results: list[dict[str, Any]] = []
    with httpx.Client(timeout=60.0) as client:
        for idx, row in enumerate(rows):
            res = evaluate_row(client, base_url, row)
            results.append(res)
            status = "PASS" if not res["why_failed"] else "FAIL"
            print(
                f"[{idx+1:02d}/{len(rows)}] #{row['id']} ({row['language']}): "
                f"{status} | change={res['actual_change']} | {res['response_ms']}ms"
            )
            if args.delay > 0 and idx < len(rows) - 1:
                time.sleep(args.delay)

    report = build_markdown_report(base_url, results)
    print("\n" + report)

    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"Saved evaluation report to {args.output}")

    unsafe = sum(1 for r in results if r["unsafe_change"])
    leaks = sum(r["number_leaks"] for r in results)
    return 1 if (unsafe > 0 or leaks > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
