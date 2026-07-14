# -*- coding: utf-8 -*-
"""
config.py — Environment loading and project-wide constants.

Reads .env from the pipeline directory first; falls back to a sibling
chat_bot/.env so the API key never has to be duplicated.
"""

import os

from dotenv import load_dotenv

# ── Locate directories ────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
_CHATBOT_DIR = os.path.join(HERE, "..", "chat_bot")

# ── Load .env ─────────────────────────────────────────────────────────────────
load_dotenv(os.path.join(HERE, ".env"), override=True)
if not os.environ.get("OPENROUTER_API_KEY"):
    load_dotenv(os.path.join(_CHATBOT_DIR, ".env"), override=True)

# ── Public constants ──────────────────────────────────────────────────────────
OPENROUTER_API_KEY: str = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL: str = os.environ.get(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
)
PIPELINE_MODEL: str = os.environ.get("PIPELINE_MODEL", "openai/gpt-4o-mini")

# Retry / quality-gate limits
MAX_JSON_RETRIES: int = 3   # parse_json() re-asks the model at most this many times
MAX_CRITIC_REDO: int = 2    # stage4_critic() requests at most this many rewrites
