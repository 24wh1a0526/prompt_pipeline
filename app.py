# -*- coding: utf-8 -*-
"""
app.py — Streamlit UI for the Support Ticket Triage Pipeline.

Run with:
    streamlit run app.py

The UI lets the user type (or choose) a customer message, runs all four
pipeline stages with live progress, and displays each stage's input/output
in expandable panels.
"""

import json

import streamlit as st

from config import PIPELINE_MODEL
from evaluator import compute_scores
from pipeline import run_pipeline

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Support Ticket Triage Pipeline",
    page_icon="🎫",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────

def _json_block(data) -> str:
    """Return pretty-printed JSON string for display in a code block."""
    if isinstance(data, dict):
        return json.dumps(data, indent=2, ensure_ascii=False)
    return str(data)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — configuration
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    enable_critic = st.toggle("Enable Stage 4 Critic", value=True)
    st.caption(f"Model: `{PIPELINE_MODEL}`")
    st.divider()
    st.markdown(
        "**Pipeline stages**\n"
        "1. 🔍 Understand — role + structured output\n"
        "2. 🧠 Reason — chain-of-thought\n"
        "3. ✍️ Produce — goal-oriented reply\n"
        "4. 🔎 Critic — self-check quality gate\n"
    )
    st.divider()
    st.markdown(
        "**Weak link:** Stage 2 (REASON) has no knowledge of actual SLA policies "
        "or customer history. Retrieval (Day 4) and CRM tool calls (Day 6–8) would "
        "close that gap."
    )

# ─────────────────────────────────────────────────────────────────────────────
# Demo inputs
# ─────────────────────────────────────────────────────────────────────────────
DEMO_INPUTS = {
    "Run 1 — Angry customer / late shipment": (
        "Hi, my name is Priya Sharma. I ordered a laptop stand (Order #ORD-8821) "
        "12 days ago and it still hasn't arrived. I've emailed your team three times "
        "with no response. This is absolutely unacceptable — I need this for work. "
        "I want a refund or I'll dispute the charge with my bank."
    ),
    "Run 2 — Billing discrepancy / calm tone": (
        "Hello, I noticed my last invoice (Order #INV-2047) shows a charge of "
        "Rs.2,499 but I thought the product was listed at Rs.1,999. Could you help "
        "clarify this? Thanks in advance."
    ),
    "Run 3 — Broken / garbled input": (
        "asdf1234 @@@@!!! xyz ORDER??? --- blad blad blad --- "
        "hello ??? ~~~~ 00000"
    ),
}

# ─────────────────────────────────────────────────────────────────────────────
# Main — header + input area
# ─────────────────────────────────────────────────────────────────────────────
st.title("🎫 Support Ticket Triage Pipeline")
st.caption(
    "A 4-stage prompt pipeline: Understand → Reason → Produce → Critic. "
    "Each stage's input and output is shown below."
)

st.divider()

col_input, col_demo = st.columns([3, 1])

with col_demo:
    st.markdown("**Quick demo inputs**")
    demo_choice = st.radio(
        "Load a demo",
        options=["(custom)"] + list(DEMO_INPUTS.keys()),
        label_visibility="collapsed",
    )

with col_input:
    if demo_choice != "(custom)":
        prefill = DEMO_INPUTS[demo_choice]
    else:
        prefill = ""

    customer_message = st.text_area(
        "Customer message",
        value=prefill,
        height=140,
        placeholder="Type or paste the customer's message here…",
    )

run_btn = st.button("▶ Run Pipeline", type="primary", use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# Pipeline execution
# ─────────────────────────────────────────────────────────────────────────────
if run_btn:
    if not customer_message.strip():
        st.warning("Please enter a customer message before running the pipeline.")
        st.stop()

    st.divider()
    st.subheader("Pipeline Output")

    # Placeholders for each stage (filled as results arrive)
    ph_stage1 = st.empty()
    ph_stage2 = st.empty()
    ph_stage3 = st.empty()
    ph_stage4 = st.empty()
    ph_final  = st.empty()

    # Status bar at the top
    status = st.status("Running pipeline…", expanded=True)
    status.write(f"Input: {customer_message[:120]!r}{'...' if len(customer_message) > 120 else ''}")

    final_result = {}

    for event in run_pipeline(customer_message, enable_critic=enable_critic):
        evt  = event["event"]
        data = event["data"]
        err  = event.get("error")

        # ── Stage 1 ──────────────────────────────────────────────────────────
        if evt == "stage1":
            status.write("✅ Stage 1 — UNDERSTAND complete")
            with ph_stage1.container():
                with st.expander("🔍 Stage 1 · UNDERSTAND (role + structured output)", expanded=True):
                    st.markdown("**Input** — raw customer message")
                    st.text(customer_message)
                    st.markdown("**Output** — structured brief")
                    st.code(_json_block(data), language="json")
                    if err:
                        st.error(f"Stage 1 error (handled gracefully): {err}")

        # ── Stage 2 ──────────────────────────────────────────────────────────
        elif evt == "stage2":
            status.write("✅ Stage 2 — REASON complete")
            with ph_stage2.container():
                with st.expander("🧠 Stage 2 · REASON (chain-of-thought)", expanded=True):
                    st.markdown("**Input** — Stage 1 brief")
                    st.code(_json_block(final_result.get("brief", data)), language="json")
                    st.markdown("**Output** — triage decision")
                    st.code(_json_block(data), language="json")
                    if data.get("reasoning"):
                        st.info(f"💭 Reasoning: {data['reasoning']}")
                    if err:
                        st.error(f"Stage 2 error (handled gracefully): {err}")

        # ── Stage 3 ──────────────────────────────────────────────────────────
        elif evt == "stage3":
            status.write("✅ Stage 3 — PRODUCE complete")
            with ph_stage3.container():
                with st.expander("✍️ Stage 3 · PRODUCE (goal-oriented reply)", expanded=True):
                    st.markdown("**Output** — draft reply")
                    st.markdown(
                        f"""<div style="background:#f0f4ff;padding:1rem;border-radius:8px;
                        border-left:4px solid #4f8ef7;font-size:0.95rem;line-height:1.6;">
                        {data.replace(chr(10), "<br>")}
                        </div>""",
                        unsafe_allow_html=True,
                    )
                    if err:
                        st.error(f"Stage 3 error (handled gracefully): {err}")

        # ── Stage 4 ──────────────────────────────────────────────────────────
        elif evt == "stage4":
            status.write("✅ Stage 4 — CRITIC complete")
            scores = compute_scores(data)
            with ph_stage4.container():
                with st.expander("🔎 Stage 4 · CRITIC (self-check / quality gate)", expanded=True):
                    st.markdown("**Quality scores**")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Accuracy",    f"{scores['accuracy']} / 5")
                    c2.metric("Tone",        f"{scores['tone']} / 5")
                    c3.metric("Conciseness", f"{scores['conciseness']} / 5")
                    c4.metric("Average",     f"{scores['average']} / 5")

                    verdict = data.get("overall", "unknown")
                    if verdict == "pass":
                        st.success(f"✅ Verdict: PASS — {data.get('feedback', '')}")
                    elif verdict == "fail":
                        st.warning(f"⚠️ Verdict: FAIL — {data.get('feedback', '')}")
                        if data.get("revised_reply"):
                            st.markdown("**Revised reply from critic**")
                            revised = data["revised_reply"]
                            st.markdown(
                                f"""<div style="background:#fff8e1;padding:1rem;border-radius:8px;
                                border-left:4px solid #f0ad4e;font-size:0.95rem;line-height:1.6;">
                                {revised.replace(chr(10), "<br>")}
                                </div>""",
                                unsafe_allow_html=True,
                            )
                    else:
                        st.info(f"Stage 4 status: {verdict}")

                    redos = data.get("_redo_attempts", 0)
                    if redos:
                        st.caption(f"Critic requested {redos} rewrite(s).")

                    if err:
                        st.error(f"Stage 4 error (handled gracefully): {err}")

        # ── Done ─────────────────────────────────────────────────────────────
        elif evt == "done":
            final_result = data

    status.update(label="Pipeline complete!", state="complete", expanded=False)

    # ── Final reply panel ────────────────────────────────────────────────────
    st.divider()
    st.subheader("📬 Final Reply")

    review = final_result.get("review") or {}
    draft  = final_result.get("draft", "")

    if enable_critic and review:
        # Prefer critic-revised reply if it failed; fall back to original draft
        if review.get("overall") == "fail" and review.get("revised_reply"):
            final_text = review["revised_reply"]
            st.caption("(Critic-revised reply)")
        elif review.get("final_reply"):
            final_text = review["final_reply"]
            st.caption("(Critic-revised reply)")
        else:
            final_text = draft
            st.caption("(Original draft — passed critic)")
    else:
        final_text = draft
        st.caption("(Stage 4 critic was disabled)")

    st.markdown(
        f"""<div style="background:#e8f5e9;padding:1.2rem 1.5rem;border-radius:10px;
        border-left:5px solid #43a047;font-size:1rem;line-height:1.8;">
        {final_text.replace(chr(10), "<br>")}
        </div>""",
        unsafe_allow_html=True,
    )

    # Word count
    word_count = len(final_text.split())
    colour = "green" if word_count <= 120 else "red"
    st.markdown(
        f"<small style='color:{colour}'>Word count: {word_count} / 120</small>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Support Ticket Triage Pipeline · Day 2 Homework · "
    f"Model: {PIPELINE_MODEL}"
)
