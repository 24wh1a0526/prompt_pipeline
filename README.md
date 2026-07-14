# 🎫 Support Ticket Triage Pipeline

A 4-stage LLM prompt pipeline that turns a raw customer support message into a
structured triage decision and a polished, quality-checked reply — with a
Streamlit UI for interactive demos.

> Day 2 Homework — "The Prompt Pipeline"

---

## How it works

The pipeline chains four prompting techniques, each stage feeding the next:

| Stage | Name | Technique | Input | Output |
|---|---|---|---|---|
| 1 | **UNDERSTAND** | Role + structured output | Raw customer message | JSON brief (name, order ID, issue type, sentiment, days waiting) |
| 2 | **REASON** | Chain-of-thought | Stage 1 brief | JSON triage decision (priority, route, escalate) with explicit reasoning |
| 3 | **PRODUCE** | Goal-oriented prompt with constraints | Brief + decision | Plain-text draft reply (≤120 words, tone rules) |
| 4 | **CRITIC** *(optional)* | Self-check / quality gate | Brief + decision + draft | Scores (accuracy, tone, conciseness) → pass, or a revised reply |

Every stage's raw JSON output is parsed with a **self-correcting retry loop**:
if the model returns invalid JSON, it's shown its own broken output plus the
parse error and asked to fix it (up to `MAX_JSON_RETRIES` times). If Stage 4
fails the quality bar, it can request up to `MAX_CRITIC_REDO` rewrites of the
draft before falling back to the best attempt.

Each stage also has a graceful fallback if the LLM call itself throws, so a
single bad response never crashes the whole run.

---

## File structure

```
.
├── prompt_pipeline.py   # Standalone, self-contained script (prompts + stages +
│                         # orchestrator + 3 demo runs). Run directly for a CLI demo.
├── app.py                # Streamlit UI — same pipeline, interactive front end
├── config.py             # Env loading + shared constants (model, retry limits)
├── utils.py               # call_llm() / parse_json() helpers (used by app.py)
└── requirements.txt       # Pinned dependencies
```

> **Note:** `prompt_pipeline.py` is fully standalone — it defines its own
> copies of `call_llm`, `parse_json`, the prompts, and all four stage
> functions, and does not import from the other files. `app.py`, `config.py`,
> and `utils.py` are a separate, modular version of the same idea.

### ⚠️ Known gap in the modular version
`app.py` imports `run_pipeline` from a `pipeline` module and `compute_scores`
from an `evaluator` module (and `utils.py` imports prompt templates from a
`prompts` module):

```python
from evaluator import compute_scores
from pipeline import run_pipeline
...
from prompts import PROMPT_JSON_RETRY
```

None of `pipeline.py`, `evaluator.py`, or `prompts.py` were included in this
upload, so `app.py` won't run as-is yet. The logic for all three already
exists in `prompt_pipeline.py` (the `PROMPT_STAGE1`–`4` constants, the
`stage1_understand` … `stage4_critic` functions, and `run_pipeline`) — it just
needs to be split out into those three files, and `run_pipeline` needs to be
turned into a generator that `yield`s `{"event": ..., "data": ..., "error": ...}`
dicts (`stage1`, `stage2`, `stage3`, `stage4`, `done`) instead of only
`print`-ing, since that's the shape `app.py` expects to iterate over. Happy to
do that split for you if you'd like.

---

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set your OpenRouter API key** in a `.env` file next to these scripts:
   ```
   OPENROUTER_API_KEY=your-key-here
   OPENROUTER_BASE_URL=https://openrouter.ai/api/v1   # optional, this is the default
   PIPELINE_MODEL=openai/gpt-4o-mini                   # optional, this is the default
   ```
   If no `.env` is found in the current directory, both `config.py` and
   `prompt_pipeline.py` also check a sibling `../chat_bot/.env`, so the key
   never has to be duplicated across projects.

---

## Running it

### Option A — CLI demo (standalone script)
```bash
python prompt_pipeline.py
```
Runs three demonstration cases end-to-end and prints every stage's input and
output:
- **Run 1** — angry customer, late shipment, refund threat
- **Run 2** — calm billing discrepancy
- **Run 3** — deliberately broken/garbled input, to prove the pipeline degrades
  gracefully instead of crashing

It finishes with a short **weak-link reflection**: Stage 2 (REASON) is
identified as the weakest stage, since it reasons only from the Stage 1 brief
with no access to real SLA policies, product catalog, or customer history —
a gap that retrieval (RAG) or CRM tool calls could close.

### Option B — Streamlit UI
```bash
streamlit run app.py
```
*(once the `pipeline`/`evaluator`/`prompts` modules above are split out)*

Lets you type a custom message or load one of the three demo inputs, toggle
Stage 4 (Critic) on/off, and watch each stage's input/output populate live in
expandable panels, plus a final formatted reply with a word-count check.

---

## Configuration reference

| Constant | Location | Default | Purpose |
|---|---|---|---|
| `PIPELINE_MODEL` | `config.py` / `prompt_pipeline.py` | `openai/gpt-4o-mini` | Model used for all 4 stages via OpenRouter |
| `MAX_JSON_RETRIES` | same | `3` | Max re-asks when a stage returns invalid JSON |
| `MAX_CRITIC_REDO` | same | `2` | Max rewrite requests from the Stage 4 critic |

---

## Dependencies

```
streamlit==1.58.0
openai==2.44.0
python-dotenv==1.2.2
```

The `openai` package is used purely as an OpenRouter-compatible client
(`base_url` pointed at `https://openrouter.ai/api/v1`), not the OpenAI API
directly.
