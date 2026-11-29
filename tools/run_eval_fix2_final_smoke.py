#!/usr/bin/env python3
"""One-off fate-only critical recheck of the FINAL post-preamble-revert code.

Not a full 42-item evaluation. Writes only to
output/eval-lme-holdout-20261122-fix2-final-smoke. Does not overwrite
the original run, fix1, or the intermediate fix2 42-item results.
Reuses runner evidence/params/scoring; does not change production algorithms.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import run_eval_lme_holdout_20261122 as ev  # noqa: E402

OUT = REPO / "output" / "eval-lme-holdout-20261122-fix2-final-smoke"
FROZEN = {
    ev.PRIOR_RUN.resolve(),
    ev.PREVIOUS_FIX.resolve(),
    ev.DEFAULT_OUT.resolve(),  # intermediate fix2 42-item results; do not overwrite
}
SMOKE_IDS = ("c01", "c02", "c03", "c04", "m02", "10e09553")
PRIOR_RESULTS = ev.PRIOR_RUN / "results.json"


def _facet_brief(result: dict) -> list[dict]:
    cov = result.get("fate_coverage") or {}
    facets = []
    for item in cov.get("facets") or cov.get("checks") or []:
        if not isinstance(item, dict):
            continue
        facets.append({
            "question": item.get("question") or item.get("facet") or item.get("text"),
            "decision": item.get("decision"),
            "reason": item.get("reason"),
            "source_index": item.get("source_index"),
            "competitor_kind": (item.get("checks") or [{}])[0].get("competitor_kind") if item.get("checks") else item.get("competitor_kind"),
            "reverse_strength": item.get("reverse_strength") or ((item.get("checks") or [{}])[0].get("reverse_strength") if item.get("checks") else None),
            "reverse_competitor": item.get("reverse_competitor") or ((item.get("checks") or [{}])[0].get("reverse_competitor") if item.get("checks") else None),
            "error": item.get("error") or item.get("probe_error"),
        })
    return facets


def _arm_brief(arm: dict) -> dict:
    res = (arm or {}).get("result") or {}
    grade = (arm or {}).get("grade") or {}
    return {
        "status": res.get("status"),
        "decision": res.get("decision"),
        "reason": res.get("reason") or res.get("verify_reason") or res.get("step_correction_decision"),
        "raw_answer": res.get("raw_answer"),
        "final_answer": res.get("answer"),
        "citations": res.get("citations") or [],
        "citation": res.get("citation"),
        "question_facets": res.get("question_facets"),
        "facet_checks": _facet_brief(res),
        "usage": res.get("usage"),
        "completion_tokens": res.get("completion_tokens"),
        "prompt_tokens": res.get("prompt_tokens"),
        "latency_s": res.get("latency_s"),
        "grade": grade,
    }


def main() -> int:
    if OUT.resolve() in FROZEN:
        raise SystemExit(f"refusing to write into a frozen directory: {OUT}")
    for frozen in FROZEN:
        if not frozen.exists():
            print(f"warning: frozen path missing: {frozen}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = ev.build_metadata(OUT)
    meta["scores_are"] = "unofficial temporary; official LongMemEval / GPT-4o were not computed"
    meta["run_kind"] = "fix2_final_smoke_fate_only"
    meta["not_a_full_42_result"] = True
    meta["smoke_ids"] = list(SMOKE_IDS)
    meta["arms"] = ["fate_verified"]
    meta["note"] = (
        "Small-batch fate_verified recheck of the final post-preamble-revert code. "
        "The intermediate 42-item fix2 scores must not be treated as this code's result."
    )
    ev.json_dump(OUT / "run_kind.json", {
        "run_kind": meta["run_kind"],
        "not_a_full_42_result": True,
        "smoke_ids": list(SMOKE_IDS),
        "frozen_not_overwritten": [str(p) for p in FROZEN],
    })

    pre = ev.preflight()
    meta["preflight"] = pre
    ev.json_dump(OUT / "preflight.json", pre)
    if pre.get("busy") or not pre.get("ports", {}).get(18081):
        ev.json_dump(OUT / "blocked.json", {"reason": "preflight_busy_or_missing_completion", "preflight": pre})
        print(json.dumps({"blocked": True, "preflight": pre}, ensure_ascii=False, indent=2), flush=True)
        return 2

    if not PRIOR_RESULTS.is_file():
        ev.json_dump(OUT / "blocked.json", {"reason": "missing_prior_results", "path": str(PRIOR_RESULTS)})
        print("missing original prior results; cannot reuse evidence", flush=True)
        return 2

    holdout = ev.load_holdout()
    lme = ev.load_lme(15, 15)
    holdout, lme = ev.apply_prior_evidence(holdout, lme, PRIOR_RESULTS)
    meta["reused_prior_evidence"] = str(PRIOR_RESULTS)
    by_id = {}
    for case in list(holdout.get("cases") or []) + list(lme.get("cases") or []):
        by_id[case["question_id"]] = case
    missing = [qid for qid in SMOKE_IDS if qid not in by_id]
    if missing:
        ev.json_dump(OUT / "blocked.json", {"reason": "smoke_ids_missing_from_prior_evidence", "missing": missing})
        print("missing smoke ids from prior evidence:", missing, flush=True)
        return 2
    cases = [by_id[qid] for qid in SMOKE_IDS]
    ev.json_dump(OUT / "selection.json", {
        "run_kind": "fix2_final_smoke_fate_only",
        "not_a_full_42_result": True,
        "smoke_ids": list(SMOKE_IDS),
        "reused_prior_evidence": str(PRIOR_RESULTS),
        "cases": [{
            "question_id": c["question_id"],
            "suite": c.get("suite"),
            "n_lines": len(c.get("lines") or []),
            "selection_rule": c.get("selection_rule"),
            "evidence_tokens_est": c.get("evidence_tokens_est"),
            "token_method": c.get("token_method"),
        } for c in cases],
    })

    started = None
    proc = None
    info = {}
    gateway = f"http://{ev.GATEWAY_HOST}:{ev.GATEWAY_PORT}"
    try:
        gpu_before = ev.gpu_snapshot()
        meta["gpu_before_gateway"] = gpu_before
        started = ev.start_gateway(OUT)
        proc, info = started["proc"], started["info"]
        # Cache-reuse decision is recorded for the report; this run uses a fresh
        # isolated cache because the fix2 cache has a dead .owner and serve()
        # would purge it.
        info_pub = {k: v for k, v in info.items() if k != "log_fh_open"}
        meta["gateway"] = info_pub
        ev.json_dump(OUT / "gateway_info.json", info_pub)
        after = info.get("gpu_after_start") or {}
        before_mem = gpu_before.get("memory_used_mib") if isinstance(gpu_before, dict) else None
        after_mem = after.get("memory_used_mib") if isinstance(after, dict) else None
        if isinstance(before_mem, int) and isinstance(after_mem, int) and after_mem - before_mem >= 3000:
            ev.json_dump(OUT / "blocked.json", {"reason": "gpu_memory_jump_after_gateway", "before": gpu_before, "after": after})
            print("GPU memory jumped by >= 3GiB after isolated gateway start; stopping our gateway.", flush=True)
            ev.stop_started(proc, info, OUT)
            return 3

        gate = ev.SerialGate()
        sessions: dict = {}
        records: list[dict] = []
        briefs: list[dict] = []
        print(f"FIX2_FINAL_SMOKE start n=6 fate_only {ev.now_shanghai()}", flush=True)
        for i, case in enumerate(cases, 1):
            rec = {
                "suite": case["suite"],
                "question_id": case["question_id"],
                "category": case.get("category"),
                "question_type": case.get("question_type"),
                "question": case["question"],
                "gold_answer": case.get("gold_answer"),
                "gold_abstain": case.get("gold_abstain"),
                "hypothesis": case.get("hypothesis"),
                "expected_source_ids": case.get("expected_source_ids"),
                "gold_values": case.get("gold_values"),
                "evidence": {
                    "n_lines": len(case.get("lines") or []),
                    "lines": case.get("lines"),
                    "selection_rule": case.get("selection_rule") or "full holdout document lines, identical for both arms",
                    "n_turns_total": case.get("n_turns_total"),
                    "n_has_answer": case.get("n_has_answer"),
                    "n_turns_selected": case.get("n_turns_selected"),
                    "evidence_tokens_est": case.get("evidence_tokens_est"),
                    "token_method": case.get("token_method"),
                    "overflow_priority": case.get("overflow_priority"),
                    "api_issue": case.get("api_issue"),
                },
                "phase": "fix2_final_smoke",
                "started_at": ev.now_shanghai(),
                "arms": {},
            }
            rec["arms"]["fate_verified"] = ev.run_case(case, "fate_verified", gateway, gate, sessions)
            rec["finished_at"] = ev.now_shanghai()
            if ev.protocol_error_in(rec["arms"]["fate_verified"]):
                rec["stop_reason"] = "protocol_error in fate_verified"
            records.append(rec)
            ev.save_progress(OUT, meta, records, f"smoke_{i}_of_{len(cases)}")
            brief = _arm_brief(rec["arms"]["fate_verified"])
            briefs.append({"question_id": rec["question_id"], "suite": rec["suite"], **brief, "stop": rec.get("stop_reason")})
            ev.json_dump(OUT / "item_briefs.json", briefs)
            print(json.dumps({
                "phase": "fix2_final_smoke",
                "i": i,
                "n": len(cases),
                "id": rec["question_id"],
                "decision": brief.get("decision"),
                "final_answer": brief.get("final_answer"),
                "citations": brief.get("citations"),
                "grade_correct": (brief.get("grade") or {}).get("correct"),
                "stop": rec.get("stop_reason"),
            }, ensure_ascii=False), flush=True)
            if rec.get("stop_reason"):
                ev.json_dump(OUT / "stopped.json", {"reason": rec["stop_reason"], "record": rec})
                print("Stopped on protocol error; remaining items not consumed.", flush=True)
                ev.save_progress(OUT, meta, records, "stopped")
                return 4
        ev.save_progress(OUT, meta, records, "fix2_final_smoke_complete")
        ev.json_dump(OUT / "item_briefs.json", briefs)
        print(json.dumps({"phase": "complete", "n": len(records), "not_a_full_42_result": True, "briefs": briefs}, ensure_ascii=False, indent=2), flush=True)
        return 0
    finally:
        meta["finished_at"] = ev.now_shanghai()
        meta["gpu_final"] = ev.gpu_snapshot()
        ev.json_dump(OUT / "meta_final.json", {k: v for k, v in meta.items()})
        if proc is not None:
            try:
                meta["gateway_stop"] = ev.stop_started(proc, info, OUT)
                ev.json_dump(OUT / "meta_final.json", {k: v for k, v in meta.items()})
            except Exception as exc:  # noqa: BLE001
                ev.json_dump(OUT / "gateway_stop_error.json", {"error": type(exc).__name__, "repr": repr(exc)})
        leftover = ev.report_leftover_plaintext(OUT)
        ev.json_dump(OUT / "leftover_plaintext.json", leftover)


if __name__ == "__main__":
    raise SystemExit(main())
