"""Unit tests for the pure functions in agent.py.

Run: pytest -q

These tests cover the parts of the agent that don't require an API key:
the tool-output enrichment (code-side arithmetic), planner-output → tool-call
translation, memory dedup + ID assignment, and reminder extraction from
message history. The LLM calls (plan_turn, agent_turn, reflect) are
integration-tested by running the agent end-to-end against the assignment's
fixed user messages.
"""
from __future__ import annotations

import json

from agent import (
    _assign_ids,
    _enrich,
    _extract_reminders,
    _fmt_commitment,
    merge_memory,
    planned_calls,
)


# ---------- _enrich ----------

def test_enrich_transactions_aggregates_debits_by_category():
    txns = [
        {"date": "2025-10-03", "amount": -1200, "category": "food_delivery", "merchant": "Swiggy"},
        {"date": "2025-10-04", "amount": -1800, "category": "food_delivery", "merchant": "Swiggy"},
        {"date": "2025-10-10", "amount": -10000, "category": "investment", "merchant": "MF SIP"},
        {"date": "2025-11-01", "amount": 120000, "category": "salary", "merchant": "Employer"},
    ]
    result = _enrich("get_recent_transactions", txns)

    assert result["spending_by_category"]["food_delivery"] == {"total_spent": 3000, "count": 2}
    assert result["spending_by_category"]["investment"] == {"total_spent": 10000, "count": 1}
    assert "salary" not in result["spending_by_category"], "credits must not appear in spending"
    assert result["total_spent"] == 13000


def test_enrich_transactions_empty_list():
    result = _enrich("get_recent_transactions", [])
    assert result == {"transactions": [], "spending_by_category": {}, "total_spent": 0}


def test_enrich_bills_sums_total():
    bills = [
        {"date": "2025-11-05", "amount": 25000, "description": "Rent"},
        {"date": "2025-11-10", "amount": 10000, "description": "SIP"},
        {"date": "2025-11-20", "amount": 8000, "description": "Credit Card"},
    ]
    result = _enrich("get_upcoming_bills", bills)
    assert result["bills"] == bills
    assert result["total"] == 43000


def test_enrich_passthrough_for_other_tools():
    payload = {"status": "set", "reminder_id": "rem_123"}
    assert _enrich("set_reminder", payload) == payload


# ---------- _assign_ids ----------

def test_assign_ids_starts_at_001_when_empty():
    items = [{"description": "a"}, {"description": "b"}]
    _assign_ids(items, "c")
    assert [x["id"] for x in items] == ["c_001", "c_002"]


def test_assign_ids_preserves_existing_and_continues():
    items = [{"id": "c_005", "description": "old"}, {"description": "new"}]
    _assign_ids(items, "c")
    assert items[0]["id"] == "c_005"
    assert items[1]["id"] == "c_006"


def test_assign_ids_handles_malformed_existing_ids():
    items = [{"id": "c_bad", "description": "x"}, {"description": "y"}]
    _assign_ids(items, "c")
    # Malformed ID is preserved; new item gets c_001 because no valid existing numbers.
    assert items[0]["id"] == "c_bad"
    assert items[1]["id"] == "c_001"


# ---------- _fmt_commitment ----------

def test_fmt_commitment_with_all_fields():
    c = {
        "description": "Transfer ₹30,000 to house fund",
        "amount_inr": 30000,
        "due_date": "2025-11-25",
        "made_on": "2025-11-03",
    }
    out = _fmt_commitment(c)
    assert "Transfer ₹30,000 to house fund" in out
    assert "₹30,000" in out
    assert "due 2025-11-25" in out
    assert "made 2025-11-03" in out


def test_fmt_commitment_without_amount_or_due_date():
    c = {"description": "Reduce food delivery", "made_on": "2025-11-03"}
    assert _fmt_commitment(c) == "- Reduce food delivery (made 2025-11-03)"


def test_fmt_commitment_missing_description_doesnt_crash():
    c = {"made_on": "2025-11-03"}
    out = _fmt_commitment(c)
    assert "made 2025-11-03" in out


# ---------- planned_calls ----------

def test_planned_calls_purchase_decision_with_reminder():
    plan = {
        "intent": "purchase_decision",
        "should_set_reminder": True,
        "reminder_proposal": {"date": "2025-11-09", "content": "Revisit MacBook"},
    }
    calls = planned_calls(plan)
    names = [name for name, _ in calls]
    assert names == ["get_account_balance", "get_upcoming_bills", "set_reminder"]
    assert ("set_reminder", {"date": "2025-11-09", "content": "Revisit MacBook"}) in calls


def test_planned_calls_informational_intent_returns_empty():
    plan = {"intent": "informational", "should_set_reminder": False, "reminder_proposal": None}
    assert planned_calls(plan) == []


def test_planned_calls_should_set_but_missing_proposal_skips_reminder():
    plan = {"intent": "budget_check", "should_set_reminder": True, "reminder_proposal": None}
    calls = planned_calls(plan)
    names = [name for name, _ in calls]
    assert "set_reminder" not in names
    # Still prefetches balance + bills for budget_check.
    assert "get_account_balance" in names
    assert "get_upcoming_bills" in names


def test_planned_calls_unknown_intent_no_prefetch():
    plan = {"intent": "weird_intent_we_dont_know", "should_set_reminder": False}
    assert planned_calls(plan) == []


# ---------- _extract_reminders ----------

def test_extract_reminders_picks_up_real_tool_calls():
    messages = [
        {"role": "user", "content": "remind me"},
        {"role": "assistant", "tool_calls": [{
            "id": "abc",
            "function": {
                "name": "set_reminder",
                "arguments": json.dumps({"date": "2025-11-25", "content": "Transfer"}),
            },
        }]},
        {"role": "tool", "tool_call_id": "abc", "content": "{\"status\": \"set\"}"},
    ]
    out = _extract_reminders(messages, "2025-11-03")
    assert out == [{
        "date": "2025-11-25", "content": "Transfer",
        "set_on": "2025-11-03", "status": "pending",
    }]


def test_extract_reminders_ignores_non_reminder_tool_calls():
    messages = [
        {"role": "assistant", "tool_calls": [{
            "id": "abc",
            "function": {"name": "get_account_balance", "arguments": "{}"},
        }]},
        {"role": "tool", "tool_call_id": "abc", "content": "{}"},
    ]
    assert _extract_reminders(messages, "2025-11-03") == []


def test_extract_reminders_ignores_assistant_prose():
    messages = [
        {"role": "assistant", "content": "I've set a reminder for you on November 25."},
    ]
    assert _extract_reminders(messages, "2025-11-03") == []


# ---------- merge_memory ----------

def test_merge_memory_dedups_identical_commitment():
    old = {
        "commitments": [{"id": "c_001", "description": "Transfer to fund", "made_on": "2025-11-03"}],
        "learned_facts": [],
        "reminders": [],
    }
    new = {
        "new_commitments": [{"description": "Transfer to fund", "made_on": "2025-11-03"}],
        "new_learned_facts": [],
        "new_reminders": [],
        "session_summary": "test",
    }
    merged = merge_memory(old, new, "2025-11-06 (Thursday)")
    assert len(merged["commitments"]) == 1
    assert merged["commitments"][0]["id"] == "c_001"


def test_merge_memory_adds_new_items_with_sequential_ids():
    old = {
        "commitments": [{"id": "c_001", "description": "old", "made_on": "2025-11-03"}],
        "learned_facts": [],
        "reminders": [],
    }
    new = {
        "new_commitments": [{"description": "new", "made_on": "2025-11-06"}],
        "new_learned_facts": [],
        "new_reminders": [],
        "session_summary": "test",
    }
    merged = merge_memory(old, new, "2025-11-06 (Thursday)")
    ids = [c["id"] for c in merged["commitments"]]
    assert ids == ["c_001", "c_002"]


def test_merge_memory_dedup_is_case_and_whitespace_insensitive():
    old = {
        "commitments": [{"id": "c_001", "description": "Transfer to fund", "made_on": "2025-11-03"}],
        "learned_facts": [],
        "reminders": [],
    }
    new = {
        "new_commitments": [{"description": "  TRANSFER TO FUND  ", "made_on": "2025-11-03"}],
        "new_learned_facts": [],
        "new_reminders": [],
        "session_summary": "",
    }
    merged = merge_memory(old, new, "2025-11-06 (Thursday)")
    assert len(merged["commitments"]) == 1


def test_merge_memory_last_session_always_overwritten():
    old = {
        "commitments": [], "learned_facts": [], "reminders": [],
        "last_session": {"date": "2025-11-03 (Monday)", "summary": "old"},
    }
    new = {
        "new_commitments": [], "new_learned_facts": [], "new_reminders": [],
        "session_summary": "new summary",
    }
    merged = merge_memory(old, new, "2025-11-06 (Thursday)")
    assert merged["last_session"] == {"date": "2025-11-06 (Thursday)", "summary": "new summary"}
