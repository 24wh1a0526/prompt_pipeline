# -*- coding: utf-8 -*-
"""
pipeline.py — Core pipeline stages for the Support Ticket Triage Pipeline.

Stages:
  stage1_understand(text)              → dict   (UNDERSTAND — role + structured output)
  stage2_reason(brief)                 → dict   (REASON — chain-of-thought)
  stage3_produce(brief, decision)      → str    (PRODUCE — goal-oriented with constraints)

Orchestrator:
  run_pipeline(text, ...)              → dict   (chains all stages, yields progress)

The critic (Stage 4) lives in evaluator.py to keep this file focused on
the core forward pass.
"""

import json
from typing import Generator

from config import PIPELINE_MODEL
from prompts import PROMPT_STAGE1, PROMPT_STAGE2, PROMPT_STAGE3
from utils import call_llm, parse_json


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — UNDERSTAND
# Technique: role prompt + structured output
# ─────────────────────────────────────────────────────────────────────────────

def stage1_understand(text: str) -> dict:
    """
    Extract key facts from a raw customer message and return them as a
    structured JSON brief.

    Handles empty / blank input gracefully by returning a sensible default
    instead of calling the model with nothing useful.

    Args:
        text: Raw customer message string.

    Returns:
        Dict with keys: customer_name, order_id, issue_type, issue_summary,
        days_waiting, sentiment.
    """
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
        '{"customer_name": "...", "order_id": "...", "issue_type": "...",'
        ' "issue_summary": "...", "days_waiting": 0, "sentiment": "..."}'
    )
    return parse_json(raw, schema_hint=schema_hint)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — REASON
# Technique: chain-of-thought
# ─────────────────────────────────────────────────────────────────────────────

def stage2_reason(brief: dict) -> dict:
    """
    Reason step by step over the Stage 1 brief to produce a triage decision:
    priority (P1/P2/P3), routing team, and escalation flag.

    Args:
        brief: The structured dict returned by stage1_understand().

    Returns:
        Dict with keys: reasoning, priority, route, escalate.
    """
    prompt = PROMPT_STAGE2.format(
        brief=json.dumps(brief, indent=2, ensure_ascii=False)
    )
    raw = call_llm(prompt)
    schema_hint = (
        '{"reasoning": "...", "priority": "P1|P2|P3",'
        ' "route": "...", "escalate": false}'
    )
    return parse_json(raw, schema_hint=schema_hint)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — PRODUCE
# Technique: goal-oriented prompt with explicit constraints
# ─────────────────────────────────────────────────────────────────────────────

def stage3_produce(brief: dict, decision: dict) -> str:
    """
    Write a polished support-reply email that meets explicit tone and length
    constraints, using the brief and triage decision as context.

    Args:
        brief:    Stage 1 output (structured customer facts).
        decision: Stage 2 output (priority / routing decision).

    Returns:
        Plain text draft reply (not JSON).
    """
    prompt = PROMPT_STAGE3.format(
        brief=json.dumps(brief, indent=2, ensure_ascii=False),
        decision=json.dumps(decision, indent=2, ensure_ascii=False),
    )
    return call_llm(prompt, temperature=0.4, max_tokens=300)


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(
    text: str,
    enable_critic: bool = True,
) -> Generator[dict, None, None]:
    """
    Chain all pipeline stages and yield progress events so callers (CLI or
    Streamlit UI) can display results incrementally.

    Each yielded dict has at minimum:
      {"event": "<stage_name>", "data": <stage output>, "error": None | str}

    Events emitted (in order):
      "stage1"  — UNDERSTAND output (dict)
      "stage2"  — REASON output (dict)
      "stage3"  — PRODUCE output (str)
      "stage4"  — CRITIC output (dict) — only if enable_critic=True
      "done"    — final summary dict

    Args:
        text:          Raw customer message.
        enable_critic: Whether to run Stage 4.

    Yields:
        Progress event dicts.
    """
    # Import here to avoid a circular dependency between pipeline / evaluator
    from evaluator import stage4_critic

    result: dict = {
        "brief":    None,
        "decision": None,
        "draft":    None,
        "review":   None,
    }

    # ── Stage 1 ──────────────────────────────────────────────────────────────
    try:
        brief = stage1_understand(text)
        result["brief"] = brief
        yield {"event": "stage1", "data": brief, "error": None}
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
        result["brief"] = brief
        yield {"event": "stage1", "data": brief, "error": str(exc)}

    # ── Stage 2 ──────────────────────────────────────────────────────────────
    try:
        decision = stage2_reason(brief)
        result["decision"] = decision
        yield {"event": "stage2", "data": decision, "error": None}
    except Exception as exc:
        decision = {
            "reasoning": "Unable to reason due to a pipeline error.",
            "priority":  "P3",
            "route":     "general_support",
            "escalate":  False,
            "_pipeline_error": str(exc),
        }
        result["decision"] = decision
        yield {"event": "stage2", "data": decision, "error": str(exc)}

    # ── Stage 3 ──────────────────────────────────────────────────────────────
    try:
        draft = stage3_produce(brief, decision)
        result["draft"] = draft
        yield {"event": "stage3", "data": draft, "error": None}
    except Exception as exc:
        draft = (
            "We have received your message and a support agent will be in touch "
            "shortly."
        )
        result["draft"] = draft
        yield {"event": "stage3", "data": draft, "error": str(exc)}

    # ── Stage 4 (optional) ───────────────────────────────────────────────────
    if enable_critic:
        try:
            review = stage4_critic(brief, decision, draft)
            result["review"] = review
            yield {"event": "stage4", "data": review, "error": None}
        except Exception as exc:
            review = {
                "overall":  "skipped",
                "feedback": "Critic stage encountered an error.",
                "_pipeline_error": str(exc),
            }
            result["review"] = review
            yield {"event": "stage4", "data": review, "error": str(exc)}

    yield {"event": "done", "data": result, "error": None}
