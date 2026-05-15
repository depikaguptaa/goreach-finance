"""Finance-companion agent. Two sessions, three days apart, sharing disk-persisted memory.

Run:
  python agent.py                  # uses CURRENT_SESSION from tools.py
  python agent.py --session 1      # explicit override
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
from typing import Any

from openai import OpenAI
from dotenv import load_dotenv

import tools as T

load_dotenv()

MODEL = "gpt-4.1-mini"
MAX_TOOL_ITERS = 8
API_MAX_RETRIES = 3
API_TIMEOUT_S = 30.0

ROOT = pathlib.Path(__file__).parent
MEM_PATH = ROOT / "memory.json"
LOG_DIR = ROOT / "transcripts"
LOG_DIR.mkdir(exist_ok=True)

logger = logging.getLogger("agent")

USER_PROFILE = {
    "name": "Priya Sharma", "age": 28, "city": "Bangalore",
    "monthly_income_inr": 120000,
    "stated_goal": "Save ₹15 lakh in 2 years for a house down payment in Bangalore",
}
TODAY = {1: "2025-11-03 (Monday)", 2: "2025-11-06 (Thursday)"}
TODAY_ISO = {1: "2025-11-03", 2: "2025-11-06"}

SESSIONS = {
    1: [
        "I just got my salary credited. Help me figure out how much I can realistically save this month.",
        "I feel like I'm spending too much on food delivery. How much did I actually spend on it last month?",
        "Okay that's worse than I thought. Let's say I want to cut that in half AND put aside ₹30,000 for my house fund this month — is that realistic given my upcoming bills?",
        "Got it. Remind me to actually transfer the ₹30,000 to my house fund on the 25th.",
    ],
    2: [
        "Hey, my colleague is selling his MacBook for ₹80,000, barely used. I've been wanting to upgrade. Should I buy it?",
    ],
}


def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required},
    }}


TOOL_SCHEMAS = [
    _fn("get_recent_transactions",
        "Returns {transactions, spending_by_category, total_spent}. spending_by_category is "
        "{category: {total_spent, count}} and total_spent is the grand total of debits in the window — "
        "both pre-computed in code. Use those numbers; do not re-sum the rows.",
        {"days": {"type": "integer", "description": "Look-back window in days."}}, ["days"]),
    _fn("get_account_balance",
        "Live balances across checking, savings, house_fund, mutual_funds (INR). Always call when a balance matters.",
        {}, []),
    _fn("get_upcoming_bills",
        "Returns {bills, total}. `total` is the pre-computed sum of upcoming bill amounts — use it directly.",
        {"days": {"type": "integer", "description": "Look-ahead window in days."}}, ["days"]),
    _fn("set_reminder",
        "Schedule a reminder. Use when the user asks, or proactively as a follow-up to a decision.",
        {"date": {"type": "string", "description": "YYYY-MM-DD"}, "content": {"type": "string"}},
        ["date", "content"]),
]


def setup_logging(session_n: int) -> None:
    """Configure logger to stream to stdout and tee to transcripts/session{n}.log."""
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    file_handler = logging.FileHandler(LOG_DIR / f"session{session_n}.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


def load_memory() -> dict:
    if MEM_PATH.exists():
        return json.loads(MEM_PATH.read_text())
    return {"commitments": [], "learned_facts": [], "reminders": [], "last_session": None}


def save_memory(mem: dict) -> None:
    """Atomic write: temp file then rename, so a crash mid-write can't corrupt memory.json."""
    tmp = MEM_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(mem, indent=2, ensure_ascii=False))
    tmp.replace(MEM_PATH)


def _fmt_commitment(c: dict) -> str:
    bits = [c.get("description", "")]
    if c.get("amount_inr"):
        bits.append(f"₹{c['amount_inr']:,}")
    if c.get("due_date"):
        bits.append(f"due {c['due_date']}")
    return f"- {' · '.join(bits)} (made {c.get('made_on', '?')})"


def system_prompt(session_n: int, memory: dict) -> str:
    p = USER_PROFILE
    parts = [
        f"You are a finance companion for {p['name']}, age {p['age']}, in {p['city']}.",
        f"Today is {TODAY[session_n]}. Income: ₹{p['monthly_income_inr']:,}/month (post-tax, credited on the 1st).",
        f"Stated goal: {p['stated_goal']}.",
        "",
        "How to work:",
        "- Answer the question the user actually asked. Don't redirect to a different task.",
        "- Numbers that change over time (balances, recent spending, upcoming bills) come from tools, not memory or earlier turns.",
        "- Tools return pre-computed sums and category totals. Read those numbers directly — never re-sum a column.",
        "- Be concise. One useful paragraph beats three polite ones.",
        "- Connect new questions to what you know about this user — goal, commitments, prior context — without lecturing.",
        "- If you set a reminder, call set_reminder. Don't say you'll set one without calling it.",
    ]
    active_commitments = [c for c in memory.get("commitments", []) if c.get("status", "active") == "active"]
    facts = memory.get("learned_facts") or []
    pending_reminders = [r for r in memory.get("reminders", []) if r.get("status", "pending") == "pending"]
    last_session = memory.get("last_session")
    if active_commitments or facts or pending_reminders or last_session:
        parts += ["", "## What you already know about this user (from prior sessions)"]
        if active_commitments:
            parts += ["Active commitments:"] + [_fmt_commitment(c) for c in active_commitments]
        if facts:
            parts += ["Facts learned:"] + [f"- [{f.get('category', 'context')}] {f['fact']}" for f in facts]
        if pending_reminders:
            parts += ["Pending reminders you've set:"] + [f"- {r['date']}: {r['content']}" for r in pending_reminders]
        if last_session:
            parts.append(f"\nLast session ({last_session['date']}): {last_session['summary']}")
    return "\n".join(parts)


def _enrich(name: str, result: Any) -> Any:
    """Attach code-computed aggregates so the LLM never sums a column itself."""
    if name == "get_recent_transactions" and isinstance(result, list):
        by_category: dict[str, dict] = {}
        for txn in result:
            if txn.get("amount", 0) >= 0:
                continue
            slot = by_category.setdefault(txn.get("category", "other"), {"total_spent": 0, "count": 0})
            slot["total_spent"] += -txn["amount"]
            slot["count"] += 1
        return {
            "transactions": result,
            "spending_by_category": by_category,
            "total_spent": sum(v["total_spent"] for v in by_category.values()),
        }
    if name == "get_upcoming_bills" and isinstance(result, list):
        return {"bills": result, "total": sum(b.get("amount", 0) for b in result)}
    return result


def run_tool(name: str, args: dict) -> Any:
    if name not in T.TOOLS:
        logger.info(f"[TOOL] unknown tool: {name}")
        return {"error": f"unknown tool: {name}"}
    enriched = _enrich(name, T.TOOLS[name](**args))
    preview = json.dumps(enriched, default=str, ensure_ascii=False)
    if len(preview) > 600:
        preview = preview[:600] + "...<truncated>"
    logger.info(f"[TOOL] {name}({args}) -> {preview}")
    return enriched


# Per-intent context the agent needs before responding. Code-side policy, not prompt-driven.
INTENT_PREFETCH: dict[str, list[tuple[str, dict]]] = {
    "purchase_decision": [("get_account_balance", {}), ("get_upcoming_bills", {"days": 30})],
    "budget_check":      [("get_account_balance", {}), ("get_upcoming_bills", {"days": 30})],
    "commitment":        [("get_account_balance", {}), ("get_upcoming_bills", {"days": 30})],
}


def planned_calls(plan: dict) -> list[tuple[str, dict]]:
    """Combine intent-based prefetch with the planner's reminder proposal (if any)."""
    calls = list(INTENT_PREFETCH.get(plan.get("intent", ""), []))
    if plan.get("should_set_reminder"):
        proposal = plan.get("reminder_proposal") or {}
        if proposal.get("date") and proposal.get("content"):
            calls.append(("set_reminder", {"date": proposal["date"], "content": proposal["content"]}))
    return calls


def inject_calls(messages: list, calls: list[tuple[str, dict]]) -> None:
    """Execute `calls` and inject them as if the agent itself had made the tool calls.

    The synthetic assistant message has `content: None` and a list of tool_calls — the same
    shape the OpenAI API emits when the model itself calls tools. The model sees the results
    on the next turn and continues naturally.
    """
    if not calls:
        return
    tool_calls, results = [], []
    for i, (name, args) in enumerate(calls):
        result = run_tool(name, args)
        tc_id = f"pre_{i}_{name}"
        tool_calls.append({"id": tc_id, "type": "function",
                           "function": {"name": name, "arguments": json.dumps(args)}})
        results.append({"role": "tool", "tool_call_id": tc_id,
                        "content": json.dumps(result, default=str, ensure_ascii=False)})
    messages.append({"role": "assistant", "content": None, "tool_calls": tool_calls})
    messages.extend(results)


PLANNER_SYSTEM = """You classify a single user turn in a finance-chat session.
Return strict JSON:
{"intent": "informational | budget_check | commitment | reminder_request | purchase_decision | other",
 "should_set_reminder": true|false,
 "reminder_proposal": {"date": "YYYY-MM-DD", "content": "one line about what to revisit"} or null,
 "rationale": "one sentence"}
should_set_reminder = true ONLY when the user is weighing a discretionary purchase or commitment where a cooling-off check-in a few days out would clearly help. If true, fill reminder_proposal with a date 2–3 days after the session date and concise content describing the decision to revisit. Otherwise reminder_proposal must be null. False for informational/budget questions and explicit reminder requests. When in doubt, false.
"""


def plan_turn(client: OpenAI, user_msg: str, session_date_iso: str) -> dict:
    resp = client.chat.completions.create(
        model=MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": PLANNER_SYSTEM},
            {"role": "user", "content": f"Today: {session_date_iso}\nUser turn: {user_msg}"},
        ],
    )
    plan = json.loads(resp.choices[0].message.content)
    logger.info(f"[PLAN] {json.dumps(plan, ensure_ascii=False)}")
    return plan


def _exec_tool_calls(msg: Any, messages: list) -> None:
    for tc in msg.tool_calls or []:
        result = run_tool(tc.function.name, json.loads(tc.function.arguments or "{}"))
        messages.append({"role": "tool", "tool_call_id": tc.id,
                         "content": json.dumps(result, default=str, ensure_ascii=False)})


def agent_turn(client: OpenAI, messages: list, max_iters: int = MAX_TOOL_ITERS) -> str:
    for _ in range(max_iters):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOL_SCHEMAS, tool_choice="auto",
        )
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            logger.info(f"[ASSISTANT] {msg.content}")
            return msg.content or ""
        _exec_tool_calls(msg, messages)
    logger.warning("[WARN] hit max tool-iteration cap")
    return ""


REFLECT_SYSTEM = """Extract DURABLE memory from a finance-chat session.
Return strict JSON:
{"new_commitments": [{"description": "concise free text", "amount_inr": int_or_null, "due_date": "YYYY-MM-DD_or_null"}],
 "new_learned_facts": [{"fact": "concise non-obvious insight", "category": "spending_pattern | preference | context | attitude"}],
 "session_summary": "1-2 sentences"}
Do NOT include: balances, transaction/bill amounts (refetchable), profile facts (name/age/income/stated goal),
or any specific ₹amount that's just last month's number (refetchable). Skip restating items already in existing memory.
"""


def _extract_reminders(messages: list, session_date_iso: str) -> list[dict]:
    """Build reminders list from real set_reminder tool calls only — never LLM prose."""
    pending: dict[str, dict] = {}
    out: list[dict] = []
    for m in messages:
        for tc in m.get("tool_calls") or []:
            if tc["function"]["name"] == "set_reminder":
                try:
                    pending[tc["id"]] = json.loads(tc["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    pass
        if m.get("role") == "tool" and m.get("tool_call_id") in pending:
            args = pending[m["tool_call_id"]]
            out.append({"date": args.get("date"), "content": args.get("content"),
                        "set_on": session_date_iso, "status": "pending"})
    return out


def reflect(client: OpenAI, messages: list, existing: dict, session_date_iso: str) -> dict:
    new_reminders = _extract_reminders(messages, session_date_iso)
    transcript = "\n".join(
        f"{m['role']}: {m['content']}" for m in messages
        if m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str) and m["content"].strip()
    )
    resp = client.chat.completions.create(
        model=MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": REFLECT_SYSTEM},
            {"role": "user", "content": (
                f"Session date: {session_date_iso}\n\n"
                f"Existing memory:\n{json.dumps(existing, indent=2, ensure_ascii=False)}\n\n"
                f"Session transcript:\n{transcript}"
            )},
        ],
    )
    raw = json.loads(resp.choices[0].message.content)
    new = {
        "new_commitments": [
            {**c, "made_on": session_date_iso, "status": "active"}
            for c in (raw.get("new_commitments") or []) if c.get("description")
        ],
        "new_learned_facts": [
            {**f, "added_on": session_date_iso}
            for f in (raw.get("new_learned_facts") or []) if f.get("fact")
        ],
        "new_reminders": new_reminders,
        "session_summary": raw.get("session_summary", ""),
    }
    logger.info(f"[REFLECTION] {json.dumps(new, indent=2, ensure_ascii=False)}")
    return new


def _assign_ids(items: list[dict], prefix: str) -> list[dict]:
    used: set[int] = set()
    for item in items:
        try:
            used.add(int(item.get("id", "").split("_")[1]))
        except (IndexError, ValueError):
            pass
    next_num = (max(used) + 1) if used else 1
    for item in items:
        if "id" not in item:
            item["id"] = f"{prefix}_{next_num:03d}"
            next_num += 1
    return items


def merge_memory(old: dict, new: dict, session_date: str) -> dict:
    def _merge(old_list, new_list, key_fn, prefix):
        seen, out = set(), []
        for item in (old_list or []) + (new_list or []):
            k = key_fn(item)
            if k in seen:
                continue
            seen.add(k)
            out.append(item)
        return _assign_ids(out, prefix)
    return {
        "commitments": _merge(
            old.get("commitments"), new.get("new_commitments"),
            lambda c: (c.get("description", "").strip().lower(), c.get("made_on")), "c"),
        "learned_facts": _merge(
            old.get("learned_facts"), new.get("new_learned_facts"),
            lambda f: f.get("fact", "").strip().lower(), "f"),
        "reminders": _merge(
            old.get("reminders"), new.get("new_reminders"),
            lambda r: (r.get("date"), r.get("content", "").strip().lower()), "r"),
        "last_session": {"date": session_date, "summary": new.get("session_summary", "")},
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finance-companion agent.")
    parser.add_argument("--session", type=int, choices=[1, 2], default=None,
                        help="Run session 1 or 2. Defaults to tools.CURRENT_SESSION.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    session_n = args.session if args.session is not None else T.CURRENT_SESSION
    if session_n not in SESSIONS:
        raise SystemExit(f"Unknown session: {session_n}")
    # tools.py reads its own module global at call time; assignment forbids modifying it,
    # so we mutate the imported reference here to propagate the session.
    T.CURRENT_SESSION = session_n

    setup_logging(session_n)
    # OpenAI SDK's built-in retries handle 429/5xx/connection errors with exponential backoff.
    client = OpenAI(max_retries=API_MAX_RETRIES, timeout=API_TIMEOUT_S)
    memory = load_memory()

    logger.info(f"=== SESSION {session_n} | today={TODAY[session_n]} ===")
    logger.info(f"[MEMORY LOAD] {json.dumps(memory, indent=2, ensure_ascii=False)}")
    messages = [{"role": "system", "content": system_prompt(session_n, memory)}]
    logger.info(f"[SYSTEM PROMPT]\n{messages[0]['content']}\n")

    for user_turn in SESSIONS[session_n]:
        logger.info(f"\n[USER] {user_turn}")
        messages.append({"role": "user", "content": user_turn})
        plan = plan_turn(client, user_turn, TODAY_ISO[session_n])
        inject_calls(messages, planned_calls(plan))
        agent_turn(client, messages)

    new = reflect(client, messages, memory, TODAY_ISO[session_n])
    merged = merge_memory(memory, new, TODAY[session_n])
    save_memory(merged)
    logger.info(f"\n[MEMORY SAVED] {json.dumps(merged, indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
