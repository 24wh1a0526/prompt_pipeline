# -*- coding: utf-8 -*-
"""
prompt_pipeline.py  -  Support-Ticket Triage Pipeline
======================================================
Day 2 Homework — The Prompt Pipeline

Task chosen: Support ticket triage
  Input  : raw customer message
  Output : structured ticket (type · priority · sentiment) + a drafted reply

Pipeline shape (4 stages):
  Stage 1 · UNDERSTAND  — role + structured output
  Stage 2 · REASON      — chain-of-thought
  Stage 3 · PRODUCE     — goal-oriented prompt with constraints
  Stage 4 · CRITIC      — self-check; sends draft back if it fails quality bar

Reuses the OpenRouter key and base URL from the existing chat_bot project.
This module is completely standalone — it never imports from chat_bot.
"""

import json
import os
import sys
import textwrap
import time

from dotenv import load_dotenv
from openai import OpenAI

# ── Load configuration ────────────────────────────────────────────────────────
# Reads .env from this directory first; falls back to chat_bot/.env so the key
# never has to be duplicated manually.
_HERE = os.path.dirname(os.path.abspath(__file__))
_CHATBOT_DIR = os.path.join(_HERE, "..", "chat_bot")

load_dotenv(os.path.join(_HERE, ".env"), override=True)
if not os.environ.get("OPENROUTER_API_KEY"):
    load_dotenv(os.path.join(_CHATBOT_DIR, ".env"), override=True)

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
PIPELINE_MODEL = os.environ.get("PIPELINE_MODEL", "openai/gpt-4o-mini")

if not OPENROUTER_API_KEY:
    raise RuntimeError(
        "OPENROUTER_API_KEY is not set. "
        "Add it to pipeline/.env or chat_bot/.env."
    )

# ── OpenAI client (pointed at OpenRouter) ────────────────────────────────────
# Mirrors exactly how chat_bot/rag.py constructs its _client.
_client = OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)

# ── Retry / safety constants ──────────────────────────────────────────────────
MAX_JSON_RETRIES = 3   # parse_json() will re-ask the model at most this many times
MAX_CRITIC_REDO  = 2   # stage4_critic() will request at most this many rewrites

# ═══════════════════════════════════════════════════════════════════════════════
# PROMPTS  (every stage has its own named constant so it's easy to inspect)
# ═══════════════════════════════════════════════════════════════════════════════

# Stage 1 — UNDERSTAND
# Role prompt + structured-output instruction so the model always returns JSON.
PROMPT_STAGE1 = """You are a senior customer-support analyst.

Read the raw customer message below and extract the key facts into a JSON object.

Rules:
- Respond with ONLY valid JSON — no prose, no markdown fences.
- Use exactly these fields (use null for anything not mentioned):
  {{
    "customer_name": "<string or null>",
    "order_id":      "<string or null>",
    "issue_type":    "<one of: billing | shipping | product | technical | other>",
    "issue_summary": "<one sentence>",
    "days_waiting":  <integer or null>,
    "sentiment":     "<one of: angry | frustrated | neutral | satisfied>"
  }}

Customer message:
\"\"\"
{text}
\"\"\"
"""

# Stage 2 — REASON
# Chain-of-thought prompt. The model must reason step by step before committing.
PROMPT_STAGE2 = """You are a support-operations manager.

You are given a structured brief about a customer issue. Reason step by step
to decide the ticket's priority and routing.

Rules:
- Respond with ONLY valid JSON — no markdown fences, no preamble.
- Think step by step INSIDE the "reasoning" field before writing "priority" and "route".
- Use exactly these fields:
  {{
    "reasoning": "<step-by-step thinking, 2-5 sentences>",
    "priority":  "<one of: P1 | P2 | P3>",
    "route":     "<one of: billing_team | logistics_team | tech_support | general_support>",
    "escalate":  <true | false>
  }}

Priority guide (use this inside your reasoning):
  P1 — urgent: customer is angry, waiting >5 days, or issue blocks core use
  P2 — normal: frustrated or neutral, waiting 1-5 days, resolvable without escalation
  P3 — low:    satisfied or minor query, no days waiting mentioned

Customer brief:
{brief}
"""

# Stage 3 — PRODUCE
# Goal-oriented prompt with explicit output constraints.
PROMPT_STAGE3 = """You are a professional customer-support writer.

Write a reply email to the customer using the brief and the triage decision below.

Constraints:
- Greet the customer by name if known; use "valued customer" otherwise.
- Acknowledge the specific issue in the first sentence.
- State what action the support team will take and by when (use "within 24 hours"
  for P1, "within 2–3 business days" for P2, and "within 5 business days" for P3).
- Keep the reply under 120 words.
- Maintain a warm, professional tone — no hollow apologies like "I apologize for
  any inconvenience", no promises the team cannot keep.
- Do NOT include a JSON wrapper — return the plain reply text only.

Customer brief:
{brief}

Triage decision:
{decision}
"""

# Stage 4 — CRITIC  (optional self-check stage)
# Critiques the draft reply and either approves it or asks for a rewrite.
PROMPT_STAGE4 = """You are a quality-assurance reviewer for a customer-support team.

Evaluate the draft reply below against the original brief and triage decision.
Grade it on three criteria (1 = poor, 5 = excellent):
  1. Accuracy    — does it address the real issue?
  2. Tone        — is it warm and professional without hollow phrases?
  3. Conciseness — is it under 120 words?

Rules:
- Respond with ONLY valid JSON — no markdown fences.
- Use exactly these fields:
  {{
    "accuracy_score":    <1-5>,
    "tone_score":        <1-5>,
    "conciseness_score": <1-5>,
    "overall":           "<pass | fail>",
    "feedback":          "<one sentence explaining why it passed or what to fix>",
    "revised_reply":     "<improved reply if overall==fail, else null>"
  }}
- overall is "pass" if all three scores >= 3, otherwise "fail".
- If overall == "fail", provide a revised_reply that fixes the noted issues.

Original brief:
{brief}

Triage decision:
{decision}

Draft reply:
\"\"\"{draft}\"\"\"
"""

# Retry prompt injected when the model returns invalid JSON
PROMPT_JSON_RETRY = """Your previous response was not valid JSON.
Error: {error}

Please respond with ONLY valid JSON matching this schema:
{schema_hint}

Your previous (broken) response:
{bad_response}
"""

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def call_llm(prompt: str, temperature: float = 0.3, max_tokens: int = 800) -> str:
    """
    Single LLM call to OpenRouter.

    Requirement: "call_llm(prompt) — one helper around your OpenRouter key."
    Mirrors the pattern used in chat_bot/rag.py (_client.chat.completions.create)
    but without RAG, tools, or session logging — prompt-only.

    Returns the raw text content of the first completion choice.
    """
    response = _client.chat.completions.create(
        model=PIPELINE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()


def parse_json(raw: str, schema_hint: str = "{}", retries: int = MAX_JSON_RETRIES) -> dict:
    """
    Parse a JSON string returned by the LLM.

    Requirement: "parse_json() with a retry — if a stage returns invalid JSON,
    re-ask with the error."

    On failure the model is shown its own bad output plus the parse error and
    asked to fix it — up to `retries` times before raising.
    """
    attempt = 0
    current = raw

    while attempt <= retries:
        # Strip markdown code fences the model sometimes wraps JSON in
        cleaned = current.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            # Remove opening fence (```json or ```) and closing fence
            lines = [l for l in lines if not l.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            if attempt == retries:
                raise ValueError(
                    f"Could not parse JSON after {retries + 1} attempts.\n"
                    f"Last error: {exc}\n"
                    f"Last response: {current[:300]}"
                ) from exc

            # Re-ask the model with the error context
            retry_prompt = PROMPT_JSON_RETRY.format(
                error=str(exc),
                schema_hint=schema_hint,
                bad_response=current[:500],
            )
            print(f"    [!] JSON parse error (attempt {attempt + 1}): {exc} -- retrying...")
            current = call_llm(retry_prompt)
            attempt += 1

    # Should never reach here, but satisfy type checker
    raise ValueError("parse_json exhausted retries")


def _show(label: str, data, indent: int = 4) -> None:
    """Print a clearly labelled stage banner with formatted JSON or plain text."""
    bar = "=" * 70
    print(f"\n{bar}")
    print(f"  {label}")
    print(bar)
    if isinstance(data, dict):
        print(json.dumps(data, indent=indent, ensure_ascii=True))
    else:
        # Plain text (Stage 3 reply, Stage 4 fallback)
        wrapped = textwrap.fill(str(data), width=70)
        print(wrapped)
    print()


# ═══════════════════════════════════════════════════════════════════════════════
# PIPELINE STAGES
# ═══════════════════════════════════════════════════════════════════════════════

def stage1_understand(text: str) -> dict:
    """
    Stage 1 — UNDERSTAND  (technique: role + structured output)

    Takes the raw customer message and returns a structured JSON brief
    with the key facts extracted.

    Requirement: "Stage 1: Understand (Role + Structured Output)"
    """
    # Guard: if the input is empty, gibberish, or too short to parse
    if not text or not text.strip():
        return {
            "customer_name": None,
            "order_id":      None,
            "issue_type":    "other",
            "issue_summary": "No message content provided.",
            "days_waiting":  None,
            "sentiment":     "neutral",
            "_input_error":  "Empty or blank input was supplied.",
        }

    prompt = PROMPT_STAGE1.format(text=text.strip())
    raw = call_llm(prompt)
    schema_hint = (
        '{"customer_name": "...", "order_id": "...", "issue_type": "...", '
        '"issue_summary": "...", "days_waiting": 0, "sentiment": "..."}'
    )
    return parse_json(raw, schema_hint=schema_hint)


def stage2_reason(brief: dict) -> dict:
    """
    Stage 2 — REASON  (technique: chain-of-thought)

    Takes the Stage 1 JSON brief and reasons step by step to produce a
    triage decision: priority (P1/P2/P3), routing, and escalation flag.

    Requirement: "Stage 2: Reason (Chain-of-Thought)"
                 "One stage must use explicit chain-of-thought."
    """
    prompt = PROMPT_STAGE2.format(brief=json.dumps(brief, indent=2, ensure_ascii=False))
    raw = call_llm(prompt)
    schema_hint = (
        '{"reasoning": "...", "priority": "P1|P2|P3", '
        '"route": "...", "escalate": false}'
    )
    return parse_json(raw, schema_hint=schema_hint)


def stage3_produce(brief: dict, decision: dict) -> str:
    """
    Stage 3 — PRODUCE  (technique: goal-oriented prompt with constraints)

    Takes Stage 1 + Stage 2 JSON and writes a polished, on-brand support
    reply that meets explicit length and tone constraints.

    Requirement: "Stage 3: Produce (Goal-Oriented Prompt)"
    Returns plain text (the draft reply), not JSON.
    """
    prompt = PROMPT_STAGE3.format(
        brief=json.dumps(brief, indent=2, ensure_ascii=False),
        decision=json.dumps(decision, indent=2, ensure_ascii=False),
    )
    return call_llm(prompt, temperature=0.4, max_tokens=300)


def stage4_critic(brief: dict, decision: dict, draft: str) -> dict:
    """
    Stage 4 — CRITIC  (optional self-check)

    Reviews the draft reply, scores it on three criteria, and either
    approves it ("pass") or provides a revised reply ("fail").
    Retries up to MAX_CRITIC_REDO times if the draft keeps failing.

    Requirement: "Stage 4: Optional Self-Critic"
    """
    for attempt in range(1, MAX_CRITIC_REDO + 2):   # +2 so the last attempt can still run
        prompt = PROMPT_STAGE4.format(
            brief=json.dumps(brief, indent=2, ensure_ascii=False),
            decision=json.dumps(decision, indent=2, ensure_ascii=False),
            draft=draft,
        )
        raw = call_llm(prompt, temperature=0.2, max_tokens=600)
        schema_hint = (
            '{"accuracy_score": 4, "tone_score": 4, "conciseness_score": 4, '
            '"overall": "pass|fail", "feedback": "...", "revised_reply": null}'
        )
        review = parse_json(raw, schema_hint=schema_hint)

        if review.get("overall") == "pass":
            review["_redo_attempts"] = attempt - 1
            return review

        # Draft failed: use the revised reply for the next round (if any remain)
        revised = review.get("revised_reply")
        if revised and attempt <= MAX_CRITIC_REDO:
            print(
                f"    Critic requested a rewrite (attempt {attempt}/{MAX_CRITIC_REDO}): "
                f"{review.get('feedback', '')}"
            )
            draft = revised
        else:
            # No more redo rounds — accept what we have
            review["_redo_attempts"] = attempt - 1
            if revised:
                review["final_reply"] = revised
            return review

    # Should not reach here
    return review


# ═══════════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════

def run_pipeline(text: str, run_label: str = "Run", enable_critic: bool = True) -> dict:
    """
    Chains all four stages and prints every stage's input and output.

    Requirement: "Implement a run_pipeline() function that prints every
                  stage's input and output."

    Args:
        text:          Raw customer message (or deliberately broken input).
        run_label:     Display name for the run banner (e.g. "Run 1").
        enable_critic: Set False to skip Stage 4 (useful for quick tests).

    Returns a dict with keys: brief, decision, draft, review (or None).
    """
    outer_bar = "#" * 70
    print(f"\n{outer_bar}")
    print(f"  {run_label.upper()}")
    print(f"  Input: {repr(text[:120])}" + ("..." if len(text) > 120 else ""))
    print(outer_bar)

    # ── Stage 1 ──────────────────────────────────────────────────────────────
    _show("STAGE 1 INPUT  ·  raw customer message", text)

    try:
        brief = stage1_understand(text)
    except Exception as exc:
        brief = {
            "customer_name": None,
            "order_id":      None,
            "issue_type":    "other",
            "issue_summary": "Could not parse input.",
            "days_waiting":  None,
            "sentiment":     "neutral",
            "_pipeline_error": str(exc),
        }
        print(f"  ⚠  Stage 1 failed gracefully: {exc}")

    _show("STAGE 1 OUTPUT  ·  UNDERSTAND  (role + structured output)", brief)

    # ── Stage 2 ──────────────────────────────────────────────────────────────
    _show("STAGE 2 INPUT  ·  structured brief (Stage 1 output)", brief)

    try:
        decision = stage2_reason(brief)
    except Exception as exc:
        decision = {
            "reasoning": "Unable to reason on the brief due to an error.",
            "priority":  "P3",
            "route":     "general_support",
            "escalate":  False,
            "_pipeline_error": str(exc),
        }
        print(f"  ⚠  Stage 2 failed gracefully: {exc}")

    _show("STAGE 2 OUTPUT  ·  REASON  (chain-of-thought)", decision)

    # ── Stage 3 ──────────────────────────────────────────────────────────────
    _show("STAGE 3 INPUT  ·  brief + decision (Stages 1 & 2 outputs)", {
        "brief": brief,
        "decision": decision,
    })

    try:
        draft = stage3_produce(brief, decision)
    except Exception as exc:
        draft = (
            "We have received your message and a support agent will be in touch shortly. "
            "We apologise for any issues you have experienced."
        )
        print(f"  ⚠  Stage 3 failed gracefully: {exc}")

    _show("STAGE 3 OUTPUT  ·  PRODUCE  (goal-oriented reply draft)", draft)

    # ── Stage 4 (optional) ───────────────────────────────────────────────────
    review = None
    if enable_critic:
        _show("STAGE 4 INPUT  ·  brief + decision + draft (all prior outputs)", {
            "brief": brief,
            "decision": decision,
            "draft": draft,
        })

        try:
            review = stage4_critic(brief, decision, draft)
        except Exception as exc:
            review = {
                "overall":   "skipped",
                "feedback":  "Critic stage encountered an error.",
                "_pipeline_error": str(exc),
            }
            print(f"  ⚠  Stage 4 failed gracefully: {exc}")

        _show("STAGE 4 OUTPUT  ·  CRITIC  (self-check / quality gate)", review)

        # If the critic provided a final revised reply, display it prominently
        final_reply = review.get("revised_reply") or review.get("final_reply") or draft
        if review.get("overall") == "fail" and review.get("revised_reply"):
            _show("  ** FINAL REPLY  (critic-revised)", final_reply)
        else:
            _show("  ** FINAL REPLY  (passed critic -- original draft)", draft)
    else:
        _show("  ** FINAL REPLY  (critic skipped)", draft)

    print(f"\n{'#' * 70}\n  END OF {run_label.upper()}\n{'#' * 70}\n")

    return {
        "brief":    brief,
        "decision": decision,
        "draft":    draft,
        "review":   review,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# THREE DEMONSTRATION TEST RUNS
# ═══════════════════════════════════════════════════════════════════════════════

# ── Run 1 — Normal, angry customer waiting for a late order ──────────────────
RUN_1_INPUT = (
    "Hi, my name is Priya Sharma. I ordered a laptop stand (Order #ORD-8821) "
    "12 days ago and it still hasn't arrived. I've emailed your team three times "
    "with no response. This is absolutely unacceptable — I need this for work. "
    "I want a refund or I'll dispute the charge with my bank."
)

# ── Run 2 — Billing confusion, calm tone ─────────────────────────────────────
RUN_2_INPUT = (
    "Hello, I noticed my last invoice (Order #INV-2047) shows a charge of ₹2,499 "
    "but I thought the product was listed at ₹1,999. Could you help clarify this? "
    "Thanks in advance."
)

# ── Run 3 — Deliberately broken / invalid input ──────────────────────────────
# Requirement: "Handle one deliberately broken input gracefully."
# This input is a garbled mix of random characters and an unrelated language,
# with no recognisable customer message content.
RUN_3_INPUT = (
    "asdf1234 @@@@!!! xyz ORDER??? --- błąd błąd błąd --- "
    "مرحبا 你好 hello ??? ~~~~ 00000"
)


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """
    Execute all three demonstration runs and print the full pipeline output.

    Requirement: "Create three demonstration test runs, including one invalid input."
    """
    # Reconfigure stdout to UTF-8 on Windows so Unicode in JSON values prints correctly.
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    print("\n" + "#" * 70)
    print("  SUPPORT TICKET TRIAGE  -  PROMPT PIPELINE  -  DAY 2 HOMEWORK")
    print("  Model :", PIPELINE_MODEL)
    print("  Stages: 4  (Understand -> Reason -> Produce -> Critic)")
    print("#" * 70)

    # Run 1 — normal, angry customer
    result1 = run_pipeline(RUN_1_INPUT, run_label="Run 1 — Angry customer / late shipment")

    # Run 2 — billing query, calm
    result2 = run_pipeline(RUN_2_INPUT, run_label="Run 2 — Billing discrepancy / calm tone")

    # Run 3 — broken / invalid input  (pipeline must not crash)
    result3 = run_pipeline(RUN_3_INPUT, run_label="Run 3 — BROKEN INPUT (garbled / multilingual gibberish)")

    # ── Weak-link reflection ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  WEAK-LINK REFLECTION")
    print("=" * 70)
    print(textwrap.fill(
        "Stage 2 (REASON) is the weakest link in this pipeline. "
        "The chain-of-thought is generated solely from the structured brief; "
        "it has no knowledge of the company's actual SLA policies, product catalogue, "
        "or customer history, so its priority and routing decisions are educated "
        "guesses at best. "
        "You would know it is weak when a P1 ticket gets routed to the wrong team "
        "or a repeat offender is treated as a first-time issue. "
        "Retrieval (Day 4) would fix the SLA/policy gap by pulling live policy "
        "documents into Stage 2's context; tool use (Days 6-8) would fix the "
        "history gap by calling a CRM API to look up past tickets before reasoning.",
        width=70,
    ))
    print()


if __name__ == "__main__":
    main()
