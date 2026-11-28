# Official Ask v20261128 — Fate ⊕ Valhalla write-pool nomination

**Branch:** `feat/mcq-option-signals-temp-joint-strength-20261127`  
**Replay artifact:** `output/failed-types-two-each-pool-nom2-20261128` (local; see companion summary JSON)  
**Score (failed-types two-each):** **7/8**

| Family | Score | Notes |
|--------|-------|-------|
| niah | 2/2 | Winner-path / Writer stable |
| cwe | 2/2 | Valhalla readout hint + Writer path |
| vt | 2/2 | VAR chain mass (`LENGTH_MASS` + `CHAIN_PRIORITY_GAIN`) |
| longbench_choice | 1/2 | C correct; D → B (Ginsburg half now in pool, still wrong letter) |

---

## 1. Product rules (locked)

1. **Front** = check / correct / supplement; **Fate is the sole emitter**.
2. Ordinary + sequence share the same verify channel; a group is one `sig_group_` signal.
3. Quality comes from engine / bound Fate probe; do not invent lexical option mass.
4. `winner_label` only after option has **corpus members**.
5. **boost / fuzzy** = output reference only; **option field** = selection reference.
6. **hybrid** deprecated / not enabled.
7. `apply_winner_fate_answer` = **path selection**, not solo answering; Writer answers; `path_hint` may correct.
8. Probe scores are retained; they are **not** the sole write-pool admission gate.

---

## 2. Architecture (this version)

```text
verify (facets)
  → bound Fate probe (score lines → native_responses)
  → thought-free collect_official_signals (selection field)
  → nominate_write_pool_indexes  ← NEW central gate
       ├ probe / multi_strength positives
       ├ sequence_id members
       ├ selection_option members (grounded only)
       └ valhalla_field_signal (selection Q: large probe-dark spans)
  → organize / candidate_pool (priority includes, cap 20)
  → Writer thought (local_answer)
  → structure 补齐 (+ late Writer if thought empty)
  → compare_multi_strength + apply_winner_fate_answer (path)
  → decide_official_output / integrate (Fate emit)
```

### Write-pool nomination (`valhalla_server/pool_nomination.py`)

| Channel | Method tag | Role |
|---------|------------|------|
| Probe / multi_strength | `multi_strength_signal` | Quality / activation |
| Sequence structure | `sequence_id_signal` | ID / VAR / numbered groups |
| Selection members | `selection_option_signal` | Option bodies grounded in corpus |
| Valhalla field | `valhalla_field_signal` | Selection-only; large contiguous **probe-dark** regions |

Field channel rules:

- Gate: `looks_like_selection_question` / choice options only (niah/cwe/vt untouched).
- Prefer dark spans **outside** lit coverage `[min(pos), max(pos)]`.
- Evenly spaced representatives per span (not endpoints-only).
- No option-keyword lexical invent-strength.

### Path vs answer

- `apply_winner_fate_answer`: selects winner `sig_group_` / indexes; Writer writes; Valhalla `path_hint` can supply set-style answers (cwe).
- Integrate prefers answered winner path, else `selection_path_writer_thought`.

### Sequence / vt

- `line_organization_mass`: ID carriers + `assign_var_priority` + length mass.
- Assign chains compound with `CHAIN_PRIORITY_GAIN` so long-ID chains beat short-ID ties.

---

## 3. Why choice D is still wrong (known residual)

Item `66f2e0bc…` gold **D** (Ginsburg maternity / FMLA framing).

- Bound probe scores China ART lines ~10 and **explicitly 0s** the Ginsburg half (even in isolation).
- Before pool nomination, write pool was China-only → Writer answered **A**.
- After pool nomination, Ginsburg field reps enter the pool → Writer moved to **B** (Ginsburg-side, still not D).
- Option bodies live only in the question → empty `member_indexes` → no `winner_label`.
- Residual: Writer / option-native still miss the FMLA “leave not for women alone” reading; not a pool-admission miss anymore.

---

## 4. Key files

| Path | Role |
|------|------|
| `valhalla_server/pool_nomination.py` | Central write-pool nominator |
| `valhalla_server/evidence.py` | Early choice + nominator before organize; late Writer after structure 补齐 |
| `valhalla_server/evidence_completion.py` | Priority includes; `CANDIDATE_LIMIT_WITH_INCLUDES=20` |
| `valhalla_server/fate_coverage.py` | Verify includes via same nominator |
| `valhalla_server/sequence_signals.py` | Groups, VAR chain mass, readout |
| `valhalla_server/choice_signals.py` | Option selection reference; no corpus_signal_winner invent |
| `valhalla_server/multi_strength.py` | Multi-strong compare + integrate |
| `valhalla_server/bound_fate.py` | Bound-model Fate probe |
| `tools/run_failed_types_two_each.py` | Failed-type replay harness |
| `tests/unit/test_pool_nomination.py` | Nomination unit tests |

---

## 5. Replay

```powershell
python -m unittest tests.unit.test_pool_nomination tests.unit.test_sequence_signals tests.unit.test_choice_signals -q
python tools/run_failed_types_two_each.py --out output/failed-types-two-each-<tag>
```

Requires bound local model (`mistral-24b-valhalla-q4` @ `http://127.0.0.1:18082/v1`) as in the harness.

---

## 6. Version consolidation notes

- Local experiment dumps under `output/failed-types-two-each-*` are **not** committed (`output/` gitignored).
- Peak consolidated replay for this tag: `pool-nom2` (7/8).
- Root one-off `_*.py` debug scripts removed as redundant.
- Hybrid remains deprecated; do not re-enable for official ask.
