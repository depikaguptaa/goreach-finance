# Solution

My submission for the AI engineer assignment. The original task description is in `ASSIGNMENT.md`; this file describes what I built and how to run it. The one-page writeup answering the four required questions is in `WRITEUP.md`.

## How to run

```bash
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env

python agent.py --session 1     # Monday, Nov 3
python agent.py --session 2     # Thursday, Nov 6 (loads memory from session 1)

pytest -q                       # unit tests for the pure functions
```

You can also omit `--session` and edit `CURRENT_SESSION` in `tools.py` per the original assignment instructions — both work.

After each run, the full transcript is written to `transcripts/session{1,2}.log` (via Python's `logging` module, teed to stdout + file) and the durable memory is written to `memory.json` via an atomic temp-file-then-rename write.

## Files

| File | Purpose |
|---|---|
| `agent.py` | The agent: planner + tool-call loop + reflection + memory merge |
| `tools.py` | Provided tool stubs (unmodified) |
| `sessions.md` | Provided exact user messages (unmodified) |
| `memory.json` | Disk-persisted typed memory, created at runtime |
| `transcripts/` | Per-session full logs with `[TOOL]`, `[PLAN]`, `[MEMORY LOAD/SAVED]`, `[REFLECTION]` markers |
| `test_agent.py` | 21 unit tests covering `_enrich`, `_assign_ids`, `_fmt_commitment`, `planned_calls`, `_extract_reminders`, `merge_memory` |
| `WRITEUP.md` | One-page writeup answering the four required questions |
| `ASSIGNMENT.md` | The original assignment description |

## Architecture

Two LLM passes per user turn, with policy in code between them:

```
user turn
    ↓
plan_turn        — LLM #1: classifies {intent, should_set_reminder, reminder_proposal}
    ↓
inject_calls     — code: prefetches per-intent tools + executes reminder proposal,
                   injects results as synthetic assistant + tool messages
    ↓
agent_turn       — LLM #2: composes response with fresh tool data + reminder in context
```

At end of session: `reflect` extracts durable memory (typed commitments, learned facts), `merge_memory` deduplicates against existing memory and assigns stable IDs.

### What's in the LLM vs in code

- **LLM**: turn-intent classification, reminder content/date drafting, final reply composition, durable-memory extraction
- **Code**: tool execution loop, per-intent prefetch policy, reminder execution, arithmetic (`_enrich` post-processes tool output so the model never sums a column), memory dedup, ID assignment, atomic disk write

### Memory schema (`memory.json`)

```json
{
  "commitments": [
    {"id": "c_001", "description": "...", "amount_inr": int|null,
     "due_date": "YYYY-MM-DD"|null, "made_on": "YYYY-MM-DD", "status": "active"}
  ],
  "learned_facts": [
    {"id": "f_001", "fact": "...", "category": "spending_pattern|preference|context|attitude",
     "added_on": "YYYY-MM-DD"}
  ],
  "reminders": [
    {"id": "r_001", "date": "YYYY-MM-DD", "content": "...",
     "set_on": "YYYY-MM-DD", "status": "pending"}
  ],
  "last_session": {"date": "...", "summary": "..."}
}
```

What's *not* stored: balances, transaction amounts, bill amounts, profile facts — anything a tool can re-derive. See `WRITEUP.md` for the reasoning.

## Reliability

- **Retries**: the OpenAI client is initialised with `max_retries=3, timeout=30.0`, so 429 / 5xx / connection errors are retried with the SDK's exponential backoff.
- **Atomic memory writes**: `save_memory` writes to `memory.json.tmp` and `Path.replace()`s into place, so a crash mid-write can't leave a partial file.
- **Reminders never trusted from prose**: `_extract_reminders` walks message history for actual `set_reminder` tool calls; the reflection LLM cannot fabricate them.
- **Logging**: standard `logging` module, formatter prints the message body unchanged. Stream + file handler so the transcript file and stdout stay in sync.

## No frameworks

Per the assignment's explicit ban. The dependencies are:

- `openai` — direct SDK client
- `python-dotenv` — `.env` loading

No LangChain, LlamaIndex, CrewAI, LangGraph, AutoGen, Mem0, MemGPT, vector store, or SQLite. The orchestration is four hand-written functions in `agent.py`.

## A note on line count

The assignment aims for under 300 lines. This implementation is ~390 because I prioritised readability over compression: type hints, module-level docstrings, atomic file writes, CLI argument parsing, named intermediate variables, no semicolons or compressed one-liners. A 270-line version of the same logic exists in git history but reads more like dense AI-output than code a senior would ship.
