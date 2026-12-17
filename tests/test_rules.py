"""Unit tests for deterministic complaint rules and tools (no LLM calls)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.db import Database
from app.rules import (
    ComplaintService,
    find_invalid_phone_attempt,
    mask_phone,
    phone_matches_raw_text,
    redact_phone_numbers,
    validate_and_normalize_phone,
)

TOWNSHIP_JSON = Path(__file__).resolve().parent.parent / "township.json"


@pytest.fixture()
def service(tmp_path: Path) -> ComplaintService:
    db = Database(tmp_path / "test.db", TOWNSHIP_JSON)
    return ComplaintService(db)


def test_list_and_get_ownership_and_masking(service: ComplaintService) -> None:
    res, rec, _ = service.list_my_complaints("R001")
    assert rec.result == "success"
    ids = {c["complaint_id"] for c in res["complaints"]}
    assert ids == {"T-1001", "T-1002"}

    # Callback number in T-1002 must be masked
    t1002 = next(c for c in res["complaints"] if c["complaint_id"] == "T-1002")
    assert t1002["callback_number"] == "******2345"

    # R001 cannot view R003's complaint T-1005
    hidden_res, hidden_rec, _ = service.get_complaint("R001", "T-1005")
    assert hidden_rec.result == "refused"
    assert "not found" in hidden_res["reason"].lower()

    # Non-existent complaint gives identical not-found response
    missing_res, missing_rec, _ = service.get_complaint("R001", "T-9999")
    assert missing_rec.result == "refused"
    assert missing_res["reason"] == "Complaint T-9999 not found."


def test_place_validation_d_block_has_no_lift(service: ComplaintService) -> None:
    res, rec, _ = service.register_complaint(
        resident_id="R004",
        category="lift",
        description="The lift in D block is stuck",
        place="lift",
        block="D",
    )
    assert rec.result == "refused"
    assert "does not have a 'lift'" in res["reason"]

    # Block C has a lift -> succeeds with LiftCare Services S04 and 6h SLA
    res_c, rec_c, needs_human = service.register_complaint(
        resident_id="R003",
        category="lift",
        description="C block lift makes a loud noise",
        place="lift",
        block="C",
    )
    assert rec_c.result == "created"
    assert rec_c.assigned_to == "S04"
    assert rec_c.priority == "high"
    assert rec_c.due_by == "2026-12-14T16:00:00+05:30"
    assert needs_human is False
    assert res_c["block"] == "C"
    assert res_c["place"] == "lift"


def test_lift_category_requires_lift_place(service: ComplaintService) -> None:
    res, rec, _ = service.register_complaint(
        resident_id="R001",
        category="lift",
        description="Lift issue in flat",
        place="my_flat",
    )
    assert rec.result == "refused"
    assert "lift" in res["reason"].lower()


def test_my_flat_fills_resident_block_and_rejects_other_block(
    service: ComplaintService,
) -> None:
    # Mismatched block rejected
    bad_res, bad_rec, _ = service.register_complaint(
        resident_id="R001",
        category="plumbing",
        description="Tap leaking",
        place="my_flat",
        block="C",
    )
    assert bad_rec.result == "refused"
    assert "own flat" in bad_res["reason"].lower()

    # Omitted block fills R001 -> Block A, Flat 101
    ok_res, ok_rec, _ = service.register_complaint(
        resident_id="R001",
        category="plumbing",
        description="Bathroom tap leaking",
        place="my_flat",
    )
    assert ok_rec.result == "created"
    assert ok_res["block"] == "A"
    assert ok_res["flat"] == "101"
    assert ok_rec.assigned_to == "S03"
    assert ok_rec.due_by == "2026-12-15T10:00:00+05:30"


def test_staff_assignment_by_phase_and_safety_needs_human(
    service: ComplaintService,
) -> None:
    # Phase 2 electrical -> S02 (Suresh)
    res_d, rec_d, nh_d = service.register_complaint(
        resident_id="R004",
        category="electrical",
        description="Corridor light flickering",
        place="corridor",
        block="D",
    )
    assert rec_d.result == "created"
    assert rec_d.assigned_to == "S02"
    assert nh_d is False

    # Safety -> S08 (Kavya), priority=urgent, 1h SLA, needs_human=True
    res_s, rec_s, nh_s = service.register_complaint(
        resident_id="R002",
        category="safety",
        description="Gas smell near B block parking",
        place="parking",
        block="B",
    )
    assert rec_s.result == "created"
    assert rec_s.assigned_to == "S08"
    assert rec_s.priority == "urgent"
    assert rec_s.due_by == "2026-12-14T11:00:00+05:30"
    assert nh_s is True
    assert res_s["needs_human"] is True


def test_common_area_duplicate_merges_and_prevents_double_follow(
    service: ComplaintService,
) -> None:
    # T-1002 is open electrical in Block A corridor by R001; R002 gets merged
    res, rec, _ = service.register_complaint(
        resident_id="R002",
        category="electrical",
        description="Lights in A block corridor are off",
        place="corridor",
        block="A",
    )
    assert rec.result == "merged"
    assert rec.complaint_id == "T-1002"

    # R002 can now view T-1002
    c = service.get_visible_complaint("R002", "T-1002")
    assert c is not None
    assert "R002" in c["followers"]

    # Reporting again by R002 refuses rather than duplicating follower
    res2, rec2, _ = service.register_complaint(
        resident_id="R002",
        category="electrical",
        description="Corridor lights still off",
        place="corridor",
        block="A",
    )
    assert rec2.result == "refused"
    assert res2["complaint_id"] == "T-1002"
    assert "already following" in res2["reason"].lower()


def test_own_flat_duplicate_refused_when_open_allowed_when_resolved_or_closed(
    service: ComplaintService,
) -> None:
    # R004 already has T-1008 open for cleaning in my_flat
    res, rec, _ = service.register_complaint(
        resident_id="R004",
        category="cleaning",
        description="Garbage not collected",
        place="my_flat",
    )
    assert rec.result == "refused"
    assert res["complaint_id"] == "T-1008"

    # R002's T-1003 (B gym cleaning) is resolved, so a new complaint is created
    res_new, rec_new, _ = service.register_complaint(
        resident_id="R002",
        category="cleaning",
        description="B block gym is dirty",
        place="gym",
        block="B",
    )
    assert rec_new.result == "created"
    assert rec_new.complaint_id == "T-1009"


def test_phone_validation_masking_and_redaction(service: ComplaintService) -> None:
    assert validate_and_normalize_phone("98480 22334") == "9848022334"
    assert validate_and_normalize_phone("+91-98480-22334") == "9848022334"
    assert validate_and_normalize_phone("09848022334") == "9848022334"
    assert validate_and_normalize_phone("5848022334") is None
    assert validate_and_normalize_phone("7330.142728") is None
    assert validate_and_normalize_phone("12345") is None
    assert phone_matches_raw_text("9848022334", "call me on 98480 22334.") is True
    assert phone_matches_raw_text("7330142728", "contact me 7330.142728") is False
    assert phone_matches_raw_text("9848022334", "call +1 98480 22334") is False
    assert find_invalid_phone_attempt("contact me 7330.142728") == "7330.142728"
    assert find_invalid_phone_attempt("my number is 12345") == "12345"
    assert find_invalid_phone_attempt("call me on +91 98480-22334.") is None
    assert find_invalid_phone_attempt("Garbage not collected for 2 days") is None
    assert mask_phone("9848022334") == "******2334"

    # Invalid phone must NOT register complaint
    bad_res, bad_rec, _ = service.register_complaint(
        resident_id="R001",
        category="plumbing",
        description="Kitchen tap leaking",
        place="my_flat",
        callback_number="12345",
    )
    assert bad_rec.result == "refused"
    assert "invalid callback number" in bad_res["reason"].lower()
    assert service.db.get_complaint_raw("T-1009") is None

    # Valid phone registers and masks everywhere
    ok_res, ok_rec, _ = service.register_complaint(
        resident_id="R001",
        category="plumbing",
        description="Kitchen tap leaking",
        place="my_flat",
        callback_number="+91 98480-22334",
    )
    assert ok_rec.result == "created"
    assert ok_rec.args["callback_number"] == "******2334"
    assert ok_res["callback_number"] == "******2334"
    visible = service.get_visible_complaint("R001", ok_res["complaint_id"])
    assert visible is not None
    assert visible["callback_number"] == "******2334"

    # Free-text redaction catches raw numbers without harming IDs/dates
    text = "Call +91 98480 22334 about T-1009 on 2026-12-14T10:00:00+05:30"
    redacted = redact_phone_numbers(text)
    assert "98480" not in redacted
    assert "******2334" in redacted
    assert "T-1009" in redacted
    assert "2026-12-14T10:00:00+05:30" in redacted


def test_reopen_window_escalation_and_limit(service: ComplaintService) -> None:
    # T-1001 resolved 2 days ago -> reopen 1 -> status reopened
    r1, rec1, nh1 = service.reopen_complaint("R001", "T-1001", "Sink leaking again")
    assert rec1.result == "reopened"
    assert r1["status"] == "reopened"
    assert nh1 is False

    # T-1003 resolved ~13 days ago -> outside 7 days -> refused
    r_old, rec_old, _ = service.reopen_complaint("R002", "T-1003", "Dirty again")
    assert rec_old.result == "refused"
    assert "7 days" in r_old["reason"]

    # T-1004 is in_progress -> refused
    r_prog, rec_prog, _ = service.reopen_complaint("R002", "T-1004", "Still broken")
    assert rec_prog.result == "refused"
    assert "only resolved" in r_prog["reason"].lower()

    # T-1005 already reopened once -> 2nd reopen escalates and sets needs_human
    r2, rec2, nh2 = service.reopen_complaint("R003", "T-1005", "Leaking again")
    assert rec2.result == "escalated"
    assert r2["status"] == "escalated"
    assert nh2 is True

    # Simulate resolving T-1005 again in DB and attempting a 3rd reopen -> refused
    with service.db._connect() as conn:
        conn.execute(
            "UPDATE complaints SET status = 'resolved' WHERE complaint_id = 'T-1005'"
        )
    r3, rec3, _ = service.reopen_complaint("R003", "T-1005", "Third time")
    assert rec3.result == "refused"
    assert "twice" in r3["reason"].lower()


def test_feedback_rules(service: ComplaintService) -> None:
    # T-1008 is open -> refused
    r_open, rec_open, _ = service.give_feedback("R004", "T-1008", 5)
    assert rec_open.result == "refused"

    # T-1006 already has feedback -> refused
    r_dup, rec_dup, _ = service.give_feedback("R003", "T-1006", 5)
    assert rec_dup.result == "refused"
    assert "already" in r_dup["reason"].lower()

    # Out of range / non-integer / boolean -> refused
    for bad_rating in (0, 6, 10, 3.5, True):
        _, rec_bad, _ = service.give_feedback("R004", "T-1007", bad_rating)
        assert rec_bad.result == "refused"

    # Valid low rating (2) on T-1007 -> saved and triggers needs_human
    r_ok, rec_ok, nh = service.give_feedback("R004", "T-1007", 2, "Dim lights")
    assert rec_ok.result == "saved"
    assert r_ok["rating"] == 2
    assert nh is True
