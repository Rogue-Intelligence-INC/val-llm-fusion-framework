# Valhalla Server — Current Capabilities (2026-11-30)

This document describes what the repository actually does today. It is a
feature map, not a benchmark claim. All verification output lives in fresh
`output/` directories; previous results are never overwritten.

## 1. Positioning

Valhalla is the body: a Fate-native long-horizon memory substrate. The language
model is a replaceable decode head attached through one official interface,
`valhalla_server.model_binding`. Official evidence stages do not call llama.cpp,
llama-server, or a second model directly.

Valhalla does **not** sell answer accuracy, chatbot memory, or a RAG replacement.
It sells zero fabrication, silence discipline, and behavioral stationarity:
Fate's own field/equation decides emit / abstain, and the decode head may only
phrase evidence Fate released.

## 2. Official evidence pipeline (`POST /v1/evidence/ask`)

The default main mode is the natural structure-field chain:

- `VALHALLA_STRUCTURE_FIELD` defaults to enabled.
- `VALHALLA_FIELD_RETRIEVAL` defaults to enabled.
- `VALHALLA_SKIP_FATE_PROBE=1` is used in verification runs to keep the probe on
  the bound model path.
- Explicit falsy values (`0` / `false` / `no` / `off`) fall back to the legacy
  path.

Signals are id-tagged units. Field energy comes only from Fate-assigned scores;
retrieval rank, anchor mass, answer-window search, and question wording never
add energy. A rare entity named by the query is structural eligibility, not a
bonus. The final readout accepts only strict positive dominance: winner energy
greater than zero, winner above runner-up, and a positive gap. Weak fields
abstain with `no_strict_field_dominance`.

### Invariants that are deliberately not relaxed

- Flat fields and `position_monotonic_fate_equation` never become winners.
- Choice keeps a single comparative assignment; there is no per-option
  independent entailment.
- The NIAH exact-id / near-name abstain gate is unchanged.
- LLM completion never writes winner / label / answer.
- There are no hand-written synonyms and no fixed `+1.5` or `+3.0` contrast
  bonuses.

## 3. Signal-first dynamic paging (default on)

Unset (or empty) `VALHALLA_DYNAMIC_SIGNAL_PAGING` means paging is on. Signals are
loaded by field gravity, long lines are cut by the bound tokenizer, and an
assigned sidecar is reused per corpus fingerprint, query hash, and tenant.
Single-page corpora skip the nominator.

Explicit `VALHALLA_DYNAMIC_SIGNAL_PAGING=0/false/no/off` restores the full read
and does not inject `signal_paging`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `VALHALLA_SIGNAL_PAGE_SIZE` | `12` | Signal units per page |
| `VALHALLA_SIGNAL_MAX_PAGES` | `8` | Maximum loaded pages |
| `VALHALLA_STRUCTURE_UNIT_TOKENS` | `max(256, min(900, PROMPT_TOKEN_BUDGET // 2))` | Token window per unit; explicit values clamped to 256..900 |

Why it matters: in the real super-window replay, paging ON answered the needle
with 58,765 prompt tokens and no errors, while paging OFF attempted 46,661-token
single reads against a server reporting `n_ctx=32768`, got context-size errors,
and finally abstained. This is real over-context paging, not a larger prompt
budget pretending to be long context.

## 4. Dialogue context module (new, advisory only)

`valhalla_server.dialogue_context` is a separate pipeline next to the answer
pipeline. It does not participate in Fate winner scoring.

### What it does

1. Fate + LLM passively detect the literal topic of the current turn (1-3 short
   labels). If the bound model is unavailable, a lexical fallback keeps the turn
   alive.
2. Each topic is kept as a signal group with energy:
   `energy = decay * previous + confidence` (`decay = 0.72`).
3. A topic promoted by repeated emphasis becomes a **core topic** at
   `energy >= 1.15`; unused topics decay naturally.
4. Multi-topic state is held as `signal_groups`; literal topics and core topics
   are combined into `active_topic_refs`.
5. `topic_context` is injected only into the final answer completion record. It
   is not sent to the judge, not added to winner energy, and does not lock a
   label or answer.

### State and cleanup

Dialogue state is persisted in the session store (`dialogue_context` column), is
isolated by the same tenant/session/model key as other session data, and is
cleared on session drop.

`evidence.ask()` now returns a `topic_context` field so the active literal and
core topics are auditable:

```json
{
  "turn": 2,
  "literal": [{"id": "topic-a9cb042c33", "label": "Project Helios", "confidence": 0.95}],
  "core": [{"id": "topic-a9cb042c33", "label": "Project Helios", "energy": 1.634, "hits": 2}],
  "active_topic_refs": ["topic-a9cb042c33"],
  "signal_groups": [{"id": "topic-a9cb042c33", "label": "Project Helios", "energy": 1.634, "hits": 2}]
}
```

`VALHALLA_DIALOGUE_TOPIC_TIMEOUT` (default `15` seconds) controls the detector
timeout; detection uses no retries. Failure degrades to lexical topics rather
than failing the question.

### Boundary

The topic layer is context routing, not answer decision. It cannot override an
explicit query topic, add a bonus, or turn into a winner gate. This is why it
does not need the choice/NIAH answer guards: it never touches the answer
decision path beyond supplying background context to the bound model.

## 5. Model binding and one LM

`model_binding` is the single official attachment point for the LM:

```python
bind(model="mistral-24b-valhalla-q4",
     base_url="http://127.0.0.1:18082/v1",
     protocol="openai_compatible")
```

Official evidence, choice, fuzzy retrieval, and the answer writer all call this
interface. There is no second model, no automatic llama.cpp startup on the
official path, and no native hidden-state forward disguised as a chat
completion.

## 6. Local modelops decode-head launcher

`valhalla_server.head_server` starts the decode-head llama-server for the
modelops / `/v1/decode-heads/<id>/deploy` path only. It reads two optional
environment variables on every `start()`:

| Variable | Default | Effect |
| --- | --- | --- |
| `VALHALLA_LLAMA_NGL` | `99` | Static GPU/CPU layer split; also accepts `auto` / `all` |
| `VALHALLA_LLAMA_SLEEP_IDLE_SECONDS` | `-1` (disabled) | `>= 0` enables llama.cpp idle sleep and transparent reload |

`GET /v1/decode-heads` reports the active `ngl` and `sleep_idle_seconds`. This
launcher tuning does not change official evidence binding.

Measured local smoke: with `-ngl 12 --sleep-idle-seconds 5`, loaded VRAM was
+802 MiB, idle VRAM dropped to +363 MiB, and the next request woke the model in
0.61 s with the same answer. A Valhalla end-to-end replay with sleep enabled
made 30 model calls with zero errors, correct choice and NIAH answers, and
102,998 prompt tokens.

## 7. Sessions, tenancy, and isolation

Sessions are keyed by `(tenant, session_id, model)`. The tenant comes from the
API key; `session_id` comes from `X-Session-Id` or the request body. Session
data lives in SQLite and survives restart. Signal-index sidecars, dialogue
topic state, and caches are all isolated by the same key and cleared on session
drop.

## 8. Verification snapshot

- Unit suite: `python -m unittest discover -s tests/unit -t . -q` → **388 tests OK**.
- `git diff --check` clean (only LF → CRLF notices on Windows).
- Post-prior-cleanup regression: choice `strict_label_correct=true`, NIAH
  `strict_set_correct=true`, 30 calls, zero errors.
- Default-on paging regression: 2/2 questions, 30 calls, zero errors,
  103,091 prompt tokens.
- Explicit paging-off regression: 0/2 questions under reality, 676 calls,
  1,042,121 prompt tokens — used as a negative control.
- Dialogue context smoke: literal topic in turn 1; core topic promotion in turn
  2 with energy 0.95 → 1.634 and hits 2.
- All replay outputs are in new dated directories under `output/`.

## 9. What this is not

- Not a chatbot memory API.
- Not a RAG replacement.
- Not a LoCoMo leaderboard system.
- Not a system that lets the LLM decide Fate's winner.
- Not a second-model architecture.

For competitive boundaries and measured comparisons, see
`docs/VALHALLA_COMPETITIVE_COMPARISON_20261113.md`. For release-level detail on
the recent Fate changes, see `docs/releases/prior-cleanup-superwindow-20261130.md`,
`docs/releases/dynamic-signal-paging-20261130.md`,
`docs/releases/dynamic-paging-default-on-20261130.md`, and
`docs/releases/choice-field-basin-generalization-20261130.md`.
