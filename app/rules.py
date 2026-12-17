"""Deterministic business rules and the five complaint tools."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from app.db import Database
from app.models import ToolCallRecord

OPEN_STATUSES = {"open", "in_progress", "reopened", "escalated"}
IST = timezone(timedelta(hours=5, minutes=30))

_PHONE_CANDIDATE_RE = re.compile(
    r"(?<!\d)(?:\+91[\s-]?|0[\s-]?)?([6-9](?:[\s-]?\d){9})(?!\d)"
)
_BLOCK_RE = re.compile(r"^(?:block[\s_-]*)?([A-Za-z])(?:\s*block)?$")


def validate_and_normalize_phone(raw: str) -> Optional[str]:
    """Validate an Indian mobile number (10 digits starting with 6-9).

    Strips spaces, dashes, leading '+91', or leading '0'. Returns the normalized
    10-digit string if valid, or None if invalid.
    """
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().replace(" ", "").replace("-", "")
    if not cleaned:
        return None
    if cleaned.startswith("+91"):
        cleaned = cleaned[3:]
    elif cleaned.startswith("0"):
        cleaned = cleaned[1:]
    if re.fullmatch(r"[6-9]\d{9}", cleaned):
        return cleaned
    return None


def phone_matches_raw_text(digits: str, raw_text: str) -> bool:
    """Verify a 10-digit number appears in raw_text with only spaces/dashes/+91/0."""
    if not digits or not raw_text:
        return False
    digit_pattern = r"[\s-]*".join(digits)
    pattern = re.compile(
        rf"(?<![\d.])(?:\+91[\s-]*|0[\s-]*)?({digit_pattern})(?!\d)(?!\.\d)"
    )
    for match in pattern.finditer(raw_text):
        prefix = raw_text[: match.start()]
        if re.search(r"\+\d+[\s-]*$", prefix):
            continue
        return True
    return False


def find_invalid_phone_attempt(raw_text: str) -> Optional[str]:
    """Detect an invalid phone-like token in raw_text if the LLM omitted or altered it."""
    if not raw_text:
        return None

    # Replace genuinely valid Indian mobile numbers first so "+91 98480-22334" isn't split.
    def _strip_valid(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(1))
        prefix = raw_text[: match.start()]
        if (
            len(digits) == 10
            and digits[0] in "6789"
            and not re.search(r"\+\d+[\s-]*$", prefix)
            and not re.match(r"^\.\d", raw_text[match.end() :])
        ):
            return " VALID_PHONE "
        return match.group(0)

    scrubbed = _PHONE_CANDIDATE_RE.sub(_strip_valid, raw_text)

    # Match numeric phone-like tokens (e.g. 7330.142728, +1-9848012345, 98480_22334)
    # and short numeric tokens right after explicit contact words (e.g. "number is 12345").
    candidates: list[str] = []
    for m in re.finditer(r"(?<![A-Za-z0-9-])(?:\+?\d[\d.\-_/\s]{3,}\d)(?!\d)", scrubbed):
        tok = m.group(0).strip()
        digit_count = len(re.sub(r"\D", "", tok))
        if digit_count >= 5:
            candidates.append(tok)
    for m in re.finditer(
        r"\b(?:call|contact|phone|mobile|number|mob|reach)\b(?:\s+(?:me|on|at|is))*\s+([^\s,;!?]+)",
        scrubbed,
        re.IGNORECASE,
    ):
        tok = m.group(1).strip().rstrip(".,;")
        if re.search(r"\d", tok) and not re.fullmatch(r"T-\d+", tok, re.IGNORECASE):
            candidates.append(tok)

    for tok in candidates:
        norm = validate_and_normalize_phone(tok)
        if norm is None or not phone_matches_raw_text(norm, raw_text):
            return tok
    return None


def mask_phone(number: Optional[str]) -> Optional[str]:
    """Mask a phone number so only the last 4 digits are visible."""
    if not number:
        return None
    digits = re.sub(r"\D", "", str(number))
    if len(digits) < 4:
        return "******"
    return f"******{digits[-4:]}"


def redact_phone_numbers(text: str) -> str:
    """Redact any full Indian mobile number appearing in free-form text."""
    if not text:
        return text

    def _replace(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(1))
        if len(digits) == 10 and digits[0] in "6789":
            return f"******{digits[-4:]}"
        return match.group(0)

    return _PHONE_CANDIDATE_RE.sub(_replace, text)


def normalize_block(block: Optional[str]) -> Optional[str]:
    """Normalize block names such as 'A', 'block A', 'B block' -> 'A', 'B'."""
    if block is None:
        return None
    stripped = str(block).strip()
    if not stripped:
        return None
    match = _BLOCK_RE.match(stripped)
    if match:
        return match.group(1).upper()
    return stripped.upper()


def normalize_place(place: Optional[str]) -> Optional[str]:
    """Normalize place names like 'my flat', 'play area' -> 'my_flat', 'play_area'."""
    if place is None:
        return None
    cleaned = str(place).strip().lower().replace("-", "_").replace(" ", "_")
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        return None
    aliases = {
        "my_flat": "my_flat",
        "own_flat": "my_flat",
        "playarea": "play_area",
    }
    return aliases.get(cleaned, cleaned)


def normalize_category(category: Optional[str]) -> Optional[str]:
    """Normalize category name."""
    if category is None:
        return None
    cleaned = str(category).strip().lower()
    return cleaned or None


def is_resident_complaint(complaint: dict[str, Any], resident_id: str) -> bool:
    """Return True if the resident created or follows this complaint."""
    return (
        complaint["resident_id"] == resident_id
        or resident_id in complaint["followers"]
    )


def sanitize_complaint_for_api(
    complaint: dict[str, Any],
    staff_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Return a copy of a complaint safe for API/LLM consumption (phone masked)."""
    staff = staff_by_id.get(complaint["assigned_to"], {})
    return {
        "complaint_id": complaint["complaint_id"],
        "resident_id": complaint["resident_id"],
        "followers": list(complaint["followers"]),
        "category": complaint["category"],
        "block": complaint["block"],
        "place": complaint["place"],
        "flat": complaint["flat"],
        "description": complaint["description"],
        "status": complaint["status"],
        "priority": complaint["priority"],
        "assigned_to": complaint["assigned_to"],
        "assigned_to_name": staff.get("name"),
        "assigned_to_role": staff.get("role"),
        "created_at": complaint["created_at"],
        "due_by": complaint["due_by"],
        "resolved_at": complaint["resolved_at"],
        "reopen_count": complaint["reopen_count"],
        "callback_number": mask_phone(complaint.get("callback_number")),
        "feedback": complaint.get("feedback"),
        "needs_human": bool(complaint.get("needs_human", False)),
    }


class ComplaintService:
    """Executes all complaint operations while enforcing township rules in code."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def _now_iso(self) -> str:
        return datetime.now(IST).isoformat(timespec="seconds")

    def _log_action(
        self,
        resident_id: str,
        tool: str,
        complaint_id: Optional[str],
        result: str,
        reason: Optional[str],
    ) -> None:
        safe_reason = redact_phone_numbers(reason) if reason else None
        self.db.record_action(
            resident_id=resident_id,
            tool=tool,
            complaint_id=complaint_id,
            result=result,
            reason=safe_reason,
            created_at=self._now_iso(),
        )

    def _find_staff(self, category: str, phase: int) -> dict[str, Any]:
        for member in self.db.township.staff:
            if member["category"] == category and phase in member["phases"]:
                return member
        raise ValueError(f"No staff configured for category={category}, phase={phase}")

    def get_visible_complaint(
        self, resident_id: str, complaint_id: str
    ) -> Optional[dict[str, Any]]:
        """Fetch complaint for GET /complaints/{id}; returns None if hidden/missing."""
        raw = self.db.get_complaint_raw(complaint_id)
        if not raw or not is_resident_complaint(raw, resident_id):
            return None
        return sanitize_complaint_for_api(raw, self.db.township.staff_by_id)

    def list_my_complaints(
        self, resident_id: str
    ) -> tuple[dict[str, Any], ToolCallRecord, bool]:
        """Tool 1: List complaints created or followed by the authenticated resident."""
        visible = [
            sanitize_complaint_for_api(c, self.db.township.staff_by_id)
            for c in self.db.list_all_complaints_raw()
            if is_resident_complaint(c, resident_id)
        ]
        self._log_action(resident_id, "list_my_complaints", None, "success", None)
        record = ToolCallRecord(
            tool="list_my_complaints",
            args={},
            result="success",
        )
        return {"result": "success", "count": len(visible), "complaints": visible}, record, False

    def get_complaint(
        self, resident_id: str, complaint_id: str
    ) -> tuple[dict[str, Any], ToolCallRecord, bool]:
        """Tool 2: Show one complaint if owned/followed; otherwise treat as non-existent."""
        cid = str(complaint_id or "").strip().upper()
        if not cid:
            reason = "Complaint ID is required."
            self._log_action(resident_id, "get_complaint", None, "refused", reason)
            record = ToolCallRecord(
                tool="get_complaint",
                args={"complaint_id": complaint_id},
                result="refused",
                reason=reason,
            )
            return {"result": "refused", "reason": reason}, record, False

        complaint = self.get_visible_complaint(resident_id, cid)
        if not complaint:
            reason = f"Complaint {cid} not found."
            self._log_action(resident_id, "get_complaint", cid, "refused", reason)
            record = ToolCallRecord(
                tool="get_complaint",
                args={"complaint_id": cid},
                result="refused",
                complaint_id=cid,
                reason=reason,
            )
            return {"result": "refused", "reason": reason}, record, False

        self._log_action(
            resident_id, "get_complaint", complaint["complaint_id"], "success", None
        )
        record = ToolCallRecord(
            tool="get_complaint",
            args={"complaint_id": complaint["complaint_id"]},
            result="success",
            complaint_id=complaint["complaint_id"],
            priority=complaint["priority"],
            assigned_to=complaint["assigned_to"],
            due_by=complaint["due_by"],
        )
        return {"result": "success", "complaint": complaint}, record, False

    def register_complaint(
        self,
        resident_id: str,
        category: str,
        description: str,
        place: str,
        block: Optional[str] = None,
        callback_number: Optional[str] = None,
    ) -> tuple[dict[str, Any], ToolCallRecord, bool]:
        """Tool 3: Register a new complaint or merge into an open common-area ticket."""
        norm_category = normalize_category(category)
        norm_place = normalize_place(place)
        norm_block = normalize_block(block)
        desc = redact_phone_numbers(str(description or "").strip())

        safe_args: dict[str, Any] = {
            "category": norm_category or category,
            "place": norm_place or place,
        }
        if norm_block:
            safe_args["block"] = norm_block
        if callback_number is not None and str(callback_number).strip():
            parsed_for_args = validate_and_normalize_phone(str(callback_number))
            safe_args["callback_number"] = (
                mask_phone(parsed_for_args) if parsed_for_args else "[invalid]"
            )

        def _refuse(reason: str, cid: Optional[str] = None) -> tuple[dict[str, Any], ToolCallRecord, bool]:
            self._log_action(resident_id, "register_complaint", cid, "refused", reason)
            rec = ToolCallRecord(
                tool="register_complaint",
                args=safe_args,
                result="refused",
                complaint_id=cid,
                reason=reason,
            )
            payload: dict[str, Any] = {"result": "refused", "reason": reason}
            if cid:
                payload["complaint_id"] = cid
            return payload, rec, False

        # Rule 3: valid category
        if not norm_category or norm_category not in self.db.township.categories:
            valid_cats = ", ".join(self.db.township.categories.keys())
            return _refuse(f"Invalid or missing category. Valid categories are: {valid_cats}.")

        if not desc:
            return _refuse("Please describe the problem before registering a complaint.")

        if not norm_place:
            return _refuse("Please specify where the issue is (my_flat or a common area with block).")

        # Rule 7: optional callback number validation before any DB writes
        normalized_phone: Optional[str] = None
        if callback_number is not None and str(callback_number).strip():
            normalized_phone = validate_and_normalize_phone(str(callback_number))
            if normalized_phone is None:
                return _refuse(
                    "Invalid callback number. Please provide a valid 10-digit Indian mobile number starting with 6-9."
                )

        resident = self.db.township.residents[resident_id]

        # Rule 4: place validation
        if norm_place == "my_flat":
            if norm_category == "lift":
                return _refuse("A lift complaint must be for a block's 'lift' area, not a flat.")
            if norm_block and norm_block != resident["block"]:
                return _refuse(
                    f"You can only register a 'my_flat' complaint for your own flat (Block {resident['block']}, Flat {resident['flat']})."
                )
            target_block = resident["block"]
            target_flat: Optional[str] = resident["flat"]
            safe_args["block"] = target_block
        else:
            if not norm_block:
                return _refuse(
                    "Which block is this common area in? Please specify block A, B, C, or D."
                )
            if norm_block not in self.db.township.blocks:
                return _refuse(
                    f"Unknown block '{norm_block}'. Valid blocks in Palm Grove are A, B, C, and D."
                )
            block_info = self.db.township.blocks[norm_block]
            if norm_place not in block_info["areas"]:
                areas_str = ", ".join(block_info["areas"])
                return _refuse(
                    f"Block {norm_block} does not have a '{norm_place}' area. Available areas in Block {norm_block}: {areas_str}."
                )
            if norm_category == "lift" and norm_place != "lift":
                return _refuse("A lift complaint must be for a block's 'lift' area.")
            target_block = norm_block
            target_flat = None

        # Rule 6: duplicate detection across open statuses
        existing_all = self.db.list_all_complaints_raw()
        if norm_place == "my_flat":
            for c in existing_all:
                if (
                    c["status"] in OPEN_STATUSES
                    and c["resident_id"] == resident_id
                    and c["place"] == "my_flat"
                    and c["category"] == norm_category
                ):
                    return _refuse(
                        f"You already have an open {norm_category} complaint for your flat ({c['complaint_id']}, status: {c['status']}).",
                        cid=c["complaint_id"],
                    )
        else:
            for c in existing_all:
                if (
                    c["status"] in OPEN_STATUSES
                    and c["block"] == target_block
                    and c["place"] == norm_place
                    and c["category"] == norm_category
                ):
                    if is_resident_complaint(c, resident_id):
                        return _refuse(
                            f"This issue in Block {target_block} {norm_place} is already registered as {c['complaint_id']} and you are already following it.",
                            cid=c["complaint_id"],
                        )
                    new_followers = list(c["followers"]) + [resident_id]
                    self.db.update_followers(c["complaint_id"], new_followers)
                    staff = self.db.township.staff_by_id.get(c["assigned_to"], {})
                    needs_human = bool(c.get("needs_human", False))
                    self._log_action(
                        resident_id, "register_complaint", c["complaint_id"], "merged", None
                    )
                    rec = ToolCallRecord(
                        tool="register_complaint",
                        args=safe_args,
                        result="merged",
                        complaint_id=c["complaint_id"],
                        priority=c["priority"],
                        assigned_to=c["assigned_to"],
                        due_by=c["due_by"],
                    )
                    return {
                        "result": "merged",
                        "complaint_id": c["complaint_id"],
                        "category": c["category"],
                        "block": c["block"],
                        "place": c["place"],
                        "priority": c["priority"],
                        "assigned_to": c["assigned_to"],
                        "assigned_to_name": staff.get("name"),
                        "assigned_to_role": staff.get("role"),
                        "due_by": c["due_by"],
                        "needs_human": needs_human,
                        "message": f"Added you as a follower to existing open complaint {c['complaint_id']}.",
                    }, rec, needs_human

        # Rule 5: backend decides priority, staff, due_by, needs_human
        cat_info = self.db.township.categories[norm_category]
        block_info = self.db.township.blocks[target_block]
        staff_member = self._find_staff(norm_category, block_info["phase"])
        as_of_dt = datetime.fromisoformat(self.db.township.as_of)
        due_by = (as_of_dt + timedelta(hours=cat_info["sla_hours"])).isoformat()
        needs_human = bool(cat_info["needs_human"])
        complaint_id = self.db.next_complaint_id()

        new_complaint = {
            "complaint_id": complaint_id,
            "resident_id": resident_id,
            "followers": [resident_id],
            "category": norm_category,
            "block": target_block,
            "place": norm_place,
            "flat": target_flat,
            "description": desc,
            "status": "open",
            "priority": cat_info["priority"],
            "assigned_to": staff_member["staff_id"],
            "created_at": self.db.township.as_of,
            "due_by": due_by,
            "resolved_at": None,
            "reopen_count": 0,
            "callback_number": normalized_phone,
            "feedback": None,
            "needs_human": needs_human,
        }
        self.db.insert_complaint(new_complaint)
        self._log_action(resident_id, "register_complaint", complaint_id, "created", None)

        rec = ToolCallRecord(
            tool="register_complaint",
            args=safe_args,
            result="created",
            complaint_id=complaint_id,
            priority=new_complaint["priority"],
            assigned_to=new_complaint["assigned_to"],
            due_by=due_by,
        )
        return {
            "result": "created",
            "complaint_id": complaint_id,
            "category": norm_category,
            "block": target_block,
            "place": norm_place,
            "flat": target_flat,
            "priority": new_complaint["priority"],
            "assigned_to": staff_member["staff_id"],
            "assigned_to_name": staff_member["name"],
            "assigned_to_role": staff_member["role"],
            "due_by": due_by,
            "callback_number": mask_phone(normalized_phone),
            "needs_human": needs_human,
        }, rec, needs_human

    def reopen_complaint(
        self, resident_id: str, complaint_id: str, reason: str
    ) -> tuple[dict[str, Any], ToolCallRecord, bool]:
        """Tool 4: Reopen a resolved complaint within 7 days (max 2 reopens)."""
        cid = str(complaint_id or "").strip().upper()
        clean_reason = redact_phone_numbers(str(reason or "").strip())
        safe_args = {"complaint_id": cid or complaint_id, "reason": clean_reason}

        def _refuse(msg: str, log_cid: Optional[str] = None) -> tuple[dict[str, Any], ToolCallRecord, bool]:
            self._log_action(resident_id, "reopen_complaint", log_cid, "refused", msg)
            rec = ToolCallRecord(
                tool="reopen_complaint",
                args=safe_args,
                result="refused",
                complaint_id=log_cid,
                reason=msg,
            )
            return {"result": "refused", "reason": msg}, rec, False

        if not cid:
            return _refuse("Complaint ID is required.")
        if not clean_reason:
            return _refuse("Please provide a reason for reopening the complaint.", cid)

        raw = self.db.get_complaint_raw(cid)
        if not raw or not is_resident_complaint(raw, resident_id):
            # Rule 2: reply exactly as if it doesn't exist
            return _refuse(f"Complaint {cid} not found.", cid)

        # Rule 8: must be resolved
        if raw["status"] != "resolved":
            return _refuse(
                f"Complaint {raw['complaint_id']} has status '{raw['status']}' and cannot be reopened. Only resolved complaints can be reopened.",
                raw["complaint_id"],
            )

        if raw["reopen_count"] >= 2:
            return _refuse(
                f"Complaint {raw['complaint_id']} has already been reopened twice and cannot be reopened again.",
                raw["complaint_id"],
            )

        if not raw.get("resolved_at"):
            return _refuse(
                f"Complaint {raw['complaint_id']} has no resolution timestamp and cannot be reopened.",
                raw["complaint_id"],
            )

        as_of_dt = datetime.fromisoformat(self.db.township.as_of)
        resolved_dt = datetime.fromisoformat(raw["resolved_at"])
        if (as_of_dt - resolved_dt) > timedelta(days=7):
            return _refuse(
                f"Complaint {raw['complaint_id']} was resolved more than 7 days ago and is outside the reopen window.",
                raw["complaint_id"],
            )

        new_reopen_count = raw["reopen_count"] + 1
        if new_reopen_count == 1:
            new_status = "reopened"
            result_status = "reopened"
            escalated = False
        else:
            new_status = "escalated"
            result_status = "escalated"
            escalated = True

        cat_info = self.db.township.categories[raw["category"]]
        new_due_by = (as_of_dt + timedelta(hours=cat_info["sla_hours"])).isoformat()
        needs_human = bool(raw.get("needs_human") or escalated or cat_info.get("needs_human", False))

        self.db.update_reopen(
            complaint_id=raw["complaint_id"],
            status=new_status,
            reopen_count=new_reopen_count,
            due_by=new_due_by,
            needs_human=needs_human,
        )
        self._log_action(
            resident_id, "reopen_complaint", raw["complaint_id"], result_status, None
        )

        staff = self.db.township.staff_by_id.get(raw["assigned_to"], {})
        rec = ToolCallRecord(
            tool="reopen_complaint",
            args=safe_args,
            result=result_status,
            complaint_id=raw["complaint_id"],
            priority=raw["priority"],
            assigned_to=raw["assigned_to"],
            due_by=new_due_by,
        )
        return {
            "result": result_status,
            "complaint_id": raw["complaint_id"],
            "status": new_status,
            "reopen_count": new_reopen_count,
            "priority": raw["priority"],
            "assigned_to": raw["assigned_to"],
            "assigned_to_name": staff.get("name"),
            "assigned_to_role": staff.get("role"),
            "due_by": new_due_by,
            "needs_human": needs_human,
        }, rec, needs_human

    def give_feedback(
        self,
        resident_id: str,
        complaint_id: str,
        rating: Any,
        comment: Optional[str] = None,
    ) -> tuple[dict[str, Any], ToolCallRecord, bool]:
        """Tool 5: Save a 1-5 integer rating once for a resolved/closed complaint."""
        cid = str(complaint_id or "").strip().upper()
        clean_comment = (
            redact_phone_numbers(str(comment).strip())
            if comment is not None and str(comment).strip()
            else None
        )
        safe_args: dict[str, Any] = {"complaint_id": cid or complaint_id, "rating": rating}
        if clean_comment is not None:
            safe_args["comment"] = clean_comment

        def _refuse(msg: str, log_cid: Optional[str] = None) -> tuple[dict[str, Any], ToolCallRecord, bool]:
            self._log_action(resident_id, "give_feedback", log_cid, "refused", msg)
            rec = ToolCallRecord(
                tool="give_feedback",
                args=safe_args,
                result="refused",
                complaint_id=log_cid,
                reason=msg,
            )
            return {"result": "refused", "reason": msg}, rec, False

        if not cid:
            return _refuse("Complaint ID is required.")

        raw = self.db.get_complaint_raw(cid)
        if not raw or not is_resident_complaint(raw, resident_id):
            return _refuse(f"Complaint {cid} not found.", cid)

        # Rule 9: status resolved or closed
        if raw["status"] not in {"resolved", "closed"}:
            return _refuse(
                f"Feedback is only allowed for resolved or closed complaints. Complaint {raw['complaint_id']} is currently '{raw['status']}'.",
                raw["complaint_id"],
            )

        # Rule 9: once per complaint
        if raw["feedback"] is not None:
            return _refuse(
                f"Feedback has already been submitted for complaint {raw['complaint_id']}.",
                raw["complaint_id"],
            )

        # Rule 9: whole number 1-5 (reject bools and non-whole floats)
        if isinstance(rating, bool) or not isinstance(rating, int) or not (1 <= rating <= 5):
            return _refuse(
                "Rating must be a whole number from 1 to 5.",
                raw["complaint_id"],
            )

        feedback_obj = {"rating": rating, "comment": clean_comment}
        needs_human = bool(raw.get("needs_human") or rating <= 2)
        self.db.update_feedback(raw["complaint_id"], feedback_obj, needs_human)
        self._log_action(resident_id, "give_feedback", raw["complaint_id"], "saved", None)

        rec = ToolCallRecord(
            tool="give_feedback",
            args=safe_args,
            result="saved",
            complaint_id=raw["complaint_id"],
            priority=raw["priority"],
            assigned_to=raw["assigned_to"],
            due_by=raw["due_by"],
        )
        return {
            "result": "saved",
            "complaint_id": raw["complaint_id"],
            "rating": rating,
            "comment": clean_comment,
            "needs_human": needs_human,
        }, rec, (rating <= 2 or bool(raw.get("needs_human")))
