# -*- coding: utf-8 -*-
"""
evaluator.py — Stage 4 CRITIC for the Support Ticket Triage Pipeline.

Provides:
  stage4_critic(brief, decision, draft) → dict

The critic reviews the Stage 3 draft reply, scores it on three criteria,
and either approves it ("pass") or requests a revised reply ("fail").
It retries up to MAX_CRITIC_REDO times if the draft keeps failing.
"""

import json

from config import MAX_CRITIC_REDO
from prompts import PROMPT_STAGE4
from utils import call_llm, parse_json


def stage4_critic(brief: dict, decision: dict, draft: str) -> dict:
    """
    Quality-gate the draft reply produced by Stage 3.

    Scores the draft on:
      - accuracy_score    (1-5): does it address the real issue?
      - tone_score        (1-5): is it warm and professional?
      - conciseness_score (1-5): is it under 120 words?

    If all three scores >= 3 the result is "pass"; otherwise "fail" and
    the model must supply a ``revised_reply``.  The revised reply is then
    re-evaluated up to ``MAX_CRITIC_REDO`` times before accepting the
    best available output.

    Args:
        brief:    Stage 1 output — structured customer facts.
        decision: Stage 2 output — triage priority / routing.
        draft:    Stage 3 output — plain-text draft reply.

    Returns:
        Dict with keys: accuracy_score, tone_score, conciseness_score,
        overall, feedback, revised_reply, _redo_attempts.
    """
    schema_hint = (
        '{"accuracy_score": 4, "tone_score": 4, "conciseness_score": 4,'
        ' "overall": "pass|fail", "feedback": "...", "revised_reply": null}'
    )

    current_draft = draft

    for attempt in range(1, MAX_CRITIC_REDO + 2):  # +2 so the last attempt still runs
        prompt = PROMPT_STAGE4.format(
            brief=json.dumps(brief, indent=2, ensure_ascii=False),
            decision=json.dumps(decision, indent=2, ensure_ascii=False),
            draft=current_draft,
        )
        raw = call_llm(prompt, temperature=0.2, max_tokens=600)
        review = parse_json(raw, schema_hint=schema_hint)

        if review.get("overall") == "pass":
            review["_redo_attempts"] = attempt - 1
            return review

        # Draft failed — use the revised reply for the next round (if any remain)
        revised = review.get("revised_reply")
        if revised and attempt <= MAX_CRITIC_REDO:
            current_draft = revised
        else:
            # No more redo rounds — return best available result
            review["_redo_attempts"] = attempt - 1
            if revised:
                review["final_reply"] = revised
            return review

    # Safety — should never reach here
    return review  # type: ignore[return-value]


def compute_scores(review: dict) -> dict:
    """
    Extract numeric scores and overall verdict from a critic review dict.

    Args:
        review: The dict returned by stage4_critic().

    Returns:
        Dict with keys: accuracy, tone, conciseness, overall, average.
    """
    accuracy    = int(review.get("accuracy_score",    0))
    tone        = int(review.get("tone_score",        0))
    conciseness = int(review.get("conciseness_score", 0))
    total       = accuracy + tone + conciseness
    average     = round(total / 3, 2) if total else 0.0

    return {
        "accuracy":    accuracy,
        "tone":        tone,
        "conciseness": conciseness,
        "overall":     review.get("overall", "unknown"),
        "average":     average,
    }
