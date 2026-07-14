# -*- coding: utf-8 -*-
"""
prompts.py — All prompt templates for the Support Ticket Triage Pipeline.

Each constant is a Python format-string. Callers fill in the placeholders
with .format(**kwargs) before passing the result to call_llm().

Stages:
  PROMPT_STAGE1  — UNDERSTAND  (role + structured output)
  PROMPT_STAGE2  — REASON      (chain-of-thought)
  PROMPT_STAGE3  — PRODUCE     (goal-oriented with constraints)
  PROMPT_STAGE4  — CRITIC      (self-check / quality gate)
  PROMPT_JSON_RETRY — re-ask when the model returns invalid JSON
"""

# ── Stage 1 · UNDERSTAND ─────────────────────────────────────────────────────
# Technique: Role prompt + structured-output instruction.
# The model must return ONLY a JSON object — no prose, no markdown fences.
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

# ── Stage 2 · REASON ─────────────────────────────────────────────────────────
# Technique: Chain-of-thought — model reasons step by step before committing.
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

# ── Stage 3 · PRODUCE ────────────────────────────────────────────────────────
# Technique: Goal-oriented prompt with explicit output constraints.
PROMPT_STAGE3 = """You are a professional customer-support writer.

Write a reply email to the customer using the brief and the triage decision below.

Constraints:
- Greet the customer by name if known; use "valued customer" otherwise.
- Acknowledge the specific issue in the first sentence.
- State what action the support team will take and by when (use "within 24 hours"
  for P1, "within 2-3 business days" for P2, and "within 5 business days" for P3).
- Keep the reply under 120 words.
- Maintain a warm, professional tone — no hollow apologies like "I apologize for
  any inconvenience", no promises the team cannot keep.
- Do NOT include a JSON wrapper — return the plain reply text only.

Customer brief:
{brief}

Triage decision:
{decision}
"""

# ── Stage 4 · CRITIC ─────────────────────────────────────────────────────────
# Technique: Self-check — critiques the draft and optionally rewrites it.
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

# ── JSON retry ────────────────────────────────────────────────────────────────
# Injected when a stage returns invalid JSON; asks the model to self-correct.
PROMPT_JSON_RETRY = """Your previous response was not valid JSON.
Error: {error}

Please respond with ONLY valid JSON matching this schema:
{schema_hint}

Your previous (broken) response:
{bad_response}
"""
