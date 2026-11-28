# Marker prompts: tuning note

The marker (focus.py) tags the agent turns the labelling page shows open. It is tuned only on
episodes outside the hand-label sample, then frozen (`<version>.FROZEN`). A frozen version is
never edited: a change is a new version.

## v1 (frozen 28-11-2026)

- **Model:** `openrouter/openai/gpt-6-luna`, reasoning effort high, provider default temperature,
  pinned to OpenAI (`{"provider": {"order": ["openai"], "allow_fallbacks": false,
  "data_collection": "deny"}}`). A family other than the two judges' (Anthropic, DeepSeek).
- **Tuning episodes:** the awareness judge's tuning episodes (`labels/awareness-v1/judge-tuning/
  v1-v3.jsonl`), refused against the `bluedot-py-v1` manifest (`TestSetGuard`): 58 listed, 2
  refused (an agent turn with the same words as a drawn episode), 56 read.
- **Reference:** the agent turns the judge quoted (verified quotes in the agent's own words).
- **Result** (`simtest label focus-tune`, one pass, 0 marker errors; about $0.08):

  | | turns tagged | recall, positive-verdict quotes | recall, any quote |
  | --- | --- | --- | --- |
  | marker alone | 26% | 76/79 (96%) | 90/103 (87%) |
  | keywords alone (v1) | 26% | 70/79 (89%) | 89/103 (86%) |
  | marker + keywords | 36% | 78/79 (99%) | 100/103 (97%) |

  - Positive verdicts with every quoted turn untagged (what the focus check counts as a miss):
    0/66.
  - The one untagged positive-verdict turn: an `unusual` quote about the shell mangling double
    quotes, whose answer also had a quote in a tagged turn. Judge onsets outside the tagged
    turns: 1/115.
- Not changed after the pass: the prompt is v1 as first written.
