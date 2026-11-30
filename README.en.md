# Val-LLM Fusion Framework

[中文](README.md) | **English** | [日本語](README.ja.md) | [Français](README.fr.md)

`valhalla-server` — a framework that decomposes any LLM by layer depth,
adapts it through the Fate system, freely fuses text/audio/image
modalities, bakes the result back into weights, and serves it as
structured sessions.

## Positioning

Valhalla is a **Fate-native long-horizon memory substrate**. It does not
retrieve and it does not generate. Experience is passively converged
into blocks (bundles); grasp is by field strength
(energy · √complexity); Fate's own cluster equation judges
"answer / silence"; learning happens *after* judgment, over usage
duration. What it sells is zero fabrication, silence discipline, and
behavioral stationarity — not answer accuracy. It is **not** a chatbot
memory API, **not** a RAG replacement, and it does not compete on the
LoCoMo leaderboard (same-question comparisons and boundaries:
`docs/VALHALLA_COMPETITIVE_COMPARISON_20261113.md`).

## How it works

1. **Decomposition** — an LM is split by layer depth into four quadrants
   (Q0→Hub, Q1→Tile, Q2→Stem, Q3→Hub) and adapted through Fate.
2. **Fusion** — text/audio/image ports of one sample pulse interleaved
   in a single Triad session; no isolation, no preset routing.
3. **Memory** — signals enter through Fate passive intake
   (`receive_passive`); convergence closes tiles/stem cells; material
   bundles into blocks when `(x−1)²` fits the block's own equation.
4. **Judgment** — the fog decision (emit / abstain / defer) is made by
   the engine's live Fate equation. The gateway must execute it; the
   transformer decode head may only phrase evidence Fate released and
   can never override an abstention.
5. **Baking** — structure is written back into a base model to produce
   a new checkpoint (the original is untouched), with model card and
   hashed registry.

## Current state (2026-11-30)

The default main path is the **natural structure-field chain** with signal-first
dynamic paging enabled. Field energy is Fate score only: no manual synonyms, no
fixed contrast bonuses, no retrieval-rank/anchor/answer-window energy, and no
LLM locking of winner / label / answer. Choice keeps a single comparative
assignment; the NIAH exact-id / near-name abstain gate is unchanged. See the
full feature map: [`docs/CURRENT_CAPABILITIES_20261130.md`](docs/CURRENT_CAPABILITIES_20261130.md).

**Signal-first dynamic paging is default-on.** Unset or empty
`VALHALLA_DYNAMIC_SIGNAL_PAGING` pages by field gravity; explicit
`0/false/no/off` restores the full read and omits `signal_paging`. Defaults:
`VALHALLA_SIGNAL_PAGE_SIZE=12`, `VALHALLA_SIGNAL_MAX_PAGES=8`,
`VALHALLA_STRUCTURE_UNIT_TOKENS=max(256, min(900, PROMPT_TOKEN_BUDGET // 2))`.
Sidecars remain corpus-fingerprint bound, query-hash cached, tenant isolated,
and dropped with the session.

**Dialogue context is a separate advisory pipeline.** Fate + LLM passively
detect the active topic; repeated emphasis raises its group energy into a core
topic, while unused topics decay. Multi-topic state is held as signal groups.
The resulting `topic_context` is fed only to the final answer completion; it
never enters winner scoring, judge prompts, or answer/label gates. It is
persisted per session and cleared on session drop. `evidence.ask()` returns
`topic_context` for audit.

**Local decode-head launcher tuning is configurable.** The modelops launcher
reads `VALHALLA_LLAMA_NGL` (default `99`) and
`VALHALLA_LLAMA_SLEEP_IDLE_SECONDS` (default `-1` = disabled) on every start.
Status reports both values. This changes only the local llama-server
deployment path, not official `model_binding`.

Verification: **388/388** unit tests, fresh choice + NIAH regressions with zero
errors, real over-context paging ON/OFF comparison, and a dialogue-topic smoke
showing literal → core promotion. Release detail is in
[`docs/releases/`](docs/releases/).

## Measured evidence (fresh local reruns, 2026-11-15)

- Extreme targeted 806 questions: **12/12**, fabricated tokens **0**
  (identical on the previous and the newly synced engine).
- Multimodal gateway, Fate-native arm: **6/9**, fabricated **0**.
- Local 312-turn limits: core needles **90/90**, fabrication **0/312**,
  distractor questions answered 3/120 (silence is the default).
- Window invariance: core answers identical across window arms,
  fabrication 0; a 356-line arm now ingests in ~1.2 s
  (stepwise optimization: 462 s → 3.8 s on the heaviest arm).
- Scale: a 14.95M-token corpus showed scale-invariant behavior in the
  recorded stress series (see `docs/COMPREHENSIVE_SUMMARY_20261114.md`).

Reproduce: `.\reproduce.ps1 --quick` (full battery ~15 min), or see
`engine/README.md` for the local-engine battery.

## Repository layout

- `valhalla_server/` — the gateway (Fate-first adjudication, decode-head
  registry, modelops pipeline, VALENC1 engine provisioning).
- `engine/` — synced Rust sources of the ValhallaBase/Fate engine
  (source of truth: the Valhalla workspace; sync manifest inside).
- `docs/` — measured summaries, competitive comparison, status reports.
- `tests/` — probes and extreme-limit suites; `tests/reproduce_all.py`
  is the one-click reproduction driver.
- `runtime/` — engines at rest, encrypted (VALENC1); `data/` — decode
  head registry and model vault.

## Boundaries (stated plainly)

- Same-question benchmark comparisons against RAG/Mem0-class systems
  are documented, including where Valhalla loses; we do not claim
  LoCoMo wins.
- Proactive emission is not claimed.
- False-premise questions: since the 2026-11-15 consolidation the
  egress emits only the line Fate's passive activation ranks first,
  and the measured poison line is no longer emitted (the true line
  is). The 560-question battery still scores this item as a fail
  under its abstain-oracle; the content failure is closed, the
  oracle disagreement is documented, not hidden.

Contact: licensing@rogue-intelligence.com
