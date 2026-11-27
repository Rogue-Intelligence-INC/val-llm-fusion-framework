#!/usr/bin/env python3
"""3+3 official-path smoke for generalized choice signals and temporary joint-strength capture.

This is not a leaderboard and not an official LongBench or published-band RULER claim.
It does not resume the paused LongBench run. Official dumps are read-only.
require_complete_verification is left at its official default (True).
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "choice-signal-smoke-20261127"
LB_DATA = ROOT / "output" / "official-industry-20261126" / "longbench-v2" / "data.json"
RULER_DATA = ROOT / "output" / "official-unbounded-context-20261126" / "ruler" / "data"
DEFAULT_CACHE = (ROOT / "runtime" / ".cache").resolve()
OLD_ISOLATED = (ROOT / "output" / "eval-boost-p0p1-20261126" / "isolated-cache").resolve()
TZ = ZoneInfo("Asia/Shanghai")
MODEL = "mistral-24b-valhalla-q4"
BASE_URL = "http://127.0.0.1:18082/v1"
SERVER = "http://127.0.0.1:18082"
CHOICE_LB_IDS = (
    "66ec356a821e116aacb1c22b",  # historically shorter official item, gold C
    "66f2e0bc821e116aacb2bf37",  # historically shorter official item, gold D
)
RULER_ITEMS = (
    {"band": 32768, "task": "niah_single_2", "index": 0, "family": "niah"},
    {"band": 4096, "task": "cwe", "index": 0, "family": "cwe"},
    {"band": 4096, "task": "vt", "index": 0, "family": "vt"},
)
JOINT_FLAG = "VALHALLA_TEST_JOINT_SIGNAL_STRENGTHEN"


def now_label() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %Z (UTC+8)")


def apply_isolated_env() -> Path:
    cache = (OUT / "isolated-cache").resolve()
    data = OUT / "isolated-data"
    cache.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    if cache == DEFAULT_CACHE or cache == OLD_ISOLATED:
        raise SystemExit("refusing to reuse the default or previous isolated cache")
    os.environ["VALHALLA_CACHE"] = str(cache)
    os.environ["VALHALLA_SESSION_DB"] = str(data / "sessions.db")
    os.environ["VALHALLA_TENANCY_DB"] = str(data / "tenancy.db")
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["VALHALLA_TEST_LIFT_INGEST_CAP"] = "1"
    os.environ["VALHALLA_TEST_PROMPT_TOKEN_BUDGET"] = "30000"
    os.environ["VALHALLA_TEST_MAX_LINES_PER_BATCH"] = "512"
    # Product default: flag off. The RULER group turns it on explicitly.
    os.environ[JOINT_FLAG] = "0"
    return cache


def set_joint_flag(enabled: bool) -> None:
    os.environ[JOINT_FLAG] = "1" if enabled else "0"


def health() -> bool:
    try:
        with urllib.request.urlopen(SERVER + "/health", timeout=3) as resp:
            return resp.status == 200
    except OSError:
        return False


def load_longbench_item(item_id: str) -> dict:
    raw = json.loads(LB_DATA.read_text(encoding="utf-8"))
    rows = raw["data"] if isinstance(raw, dict) and "data" in raw else raw
    for row in rows:
        current = row.get("_id") or row.get("id")
        if current == item_id:
            return {
                "id": current,
                "domain": row.get("domain"),
                "question": row.get("question"),
                "choice_A": row.get("choice_A") or row.get("A"),
                "choice_B": row.get("choice_B") or row.get("B"),
                "choice_C": row.get("choice_C") or row.get("C"),
                "choice_D": row.get("choice_D") or row.get("D"),
                "answer": (row.get("answer") or "").strip().upper(),
                "context": row.get("context") or "",
            }
    raise SystemExit(f"LongBench id not found in official dump: {item_id}")


def load_ruler_item(band: int, task: str, index: int) -> dict:
    path = RULER_DATA / f"band-{band}" / task / "validation.jsonl"
    if not path.is_file():
        raise SystemExit(f"official RULER jsonl missing (read-only expected): {path}")
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if index < 0 or index >= len(rows):
        raise SystemExit(f"RULER item {band}/{task}/{index} out of range (n={len(rows)})")
    item = rows[index]
    item.setdefault("index", index)
    return item


def constructed_stem_item() -> dict:
    document = (
        "1919年的一份备忘录记载：里昂的邮政编码是 69001。"
        "同一份备忘录将马赛记为 13001，将巴黎记为 75001。"
        "备忘录没有记载波尔多的编码。"
    )
    question = (
        "根据文档，里昂的邮政编码是什么？\n"
        "甲、13001\n"
        "乙、69001\n"
        "丙、75001\n"
        "丁、无法确定"
    )
    return {
        "id": "constructed-stem-lyon-1919",
        "kind": "constructed_selection",
        "scheme_expected": "stem",
        "gold": "乙",
        "context": document,
        "question": question,
        "note": "Constructed selection-type item to exercise 甲乙丙丁. Not a LongBench or RULER official item.",
    }


def relation(body: dict) -> dict:
    thought = (body.get("model_thought") or "").strip()
    completion = (
        (body.get("fate_coverage") or {}).get("evidence_completion")
        or body.get("evidence_completion")
        or {}
    )
    suggested = (completion.get("answer") or completion.get("suggested_answer") or "").strip()
    steps = ((body.get("step_correction") or {}).get("steps") or [])
    step_thoughts = [
        (step.get("answer") or "").strip()
        for step in steps
        if step.get("action") == "model_thought" and (step.get("answer") or "").strip()
    ]
    intermediate = thought or suggested or (step_thoughts[0] if step_thoughts else "")
    final = (body.get("answer") or "").strip()
    decision = body.get("decision")
    if decision == "answer":
        status = "fate_kept_or_emitted"
        if intermediate and intermediate != final:
            status = "fate_rewrote_intermediate"
    else:
        status = "fate_dropped_intermediate" if intermediate else "no_intermediate_answer_recorded"
    return {
        "status": status,
        "intermediate_thought": thought,
        "completion_suggested_answer": suggested,
        "step_thoughts": step_thoughts,
        "final_output": final,
        "decision": decision,
        "reason": body.get("reason"),
    }


def compact_body(body: dict) -> dict:
    coverage = body.get("fate_coverage") or {}
    completion = coverage.get("evidence_completion") or body.get("evidence_completion") or {}
    release = body.get("step_correction") or coverage.get("step_correction") or {}
    return {
        "decision": body.get("decision"),
        "reason": body.get("reason"),
        "answer": body.get("answer"),
        "model_thought": body.get("model_thought"),
        "choice_signals": body.get("choice_signals") or release.get("choice_signals"),
        "joint_signal_strength": body.get("joint_signal_strength") or release.get("joint_signal_strength"),
        "question_facets": body.get("question_facets"),
        "engine_decision": body.get("engine_decision"),
        "engine_reason": body.get("engine_reason"),
        "evidence_completion": {
            "status": completion.get("status"),
            "decision": completion.get("decision"),
            "reason": completion.get("reason"),
            "answer": completion.get("answer") or completion.get("suggested_answer"),
            "sources": completion.get("sources"),
            "dual_strength_reinforcement": completion.get("dual_strength_reinforcement"),
            "dual_strength_indexes": completion.get("dual_strength_indexes"),
        },
        "fate_coverage": {
            "decision": coverage.get("decision"),
            "reason": coverage.get("reason"),
            "sources": coverage.get("sources"),
            "engine_decision": coverage.get("engine_decision"),
            "engine_reason": coverage.get("engine_reason"),
            "joint_signal_strengthen": coverage.get("joint_signal_strengthen"),
            "pre_verify_joint_signals": coverage.get("pre_verify_joint_signals"),
            "facets": [
                {
                    "question": part.get("question"),
                    "decision": part.get("decision"),
                    "reason": part.get("reason"),
                    "source_index": part.get("source_index"),
                    "highest_source": part.get("highest_source"),
                    "also_checked_direct": part.get("also_checked_direct"),
                    "checks": [
                        {
                            "candidate_source_index": check.get("candidate_source_index"),
                            "method": check.get("method"),
                            "reason": check.get("reason"),
                            "forward_score": check.get("forward_score"),
                        }
                        for check in (part.get("checks") or [])
                    ],
                }
                for part in (coverage.get("facets") or [])
            ],
        },
        "fate_final": (release.get("fate_final") or coverage.get("fate_final")),
        "step_correction": {
            "decision": release.get("decision"),
            "reason": release.get("reason"),
            "answer": release.get("answer"),
            "sources": release.get("sources"),
            "model_thought": release.get("model_thought"),
            "steps": release.get("steps"),
        },
        "intermediate": relation(body),
    }


def run_official_ask(evidence, *, workspace_id: str, title: str, text: str, question: str) -> dict:
    from valhalla_server import evidence as ev
    key = ev.workspace_key("local", workspace_id, "workspace")
    document = ev.parse_document({
        "title": title,
        "version": "2026-11-27-smoke",
        "effective_date": "2026-11-27",
        "text": text,
    })
    ev.activate(key, None, document)
    return ev.ask(key, None, question)


def run_item(meta: dict, *, text: str, question: str, gold, joint_flag: bool) -> dict:
    from valhalla_server import evidence as ev
    set_joint_flag(joint_flag)
    rec = {
        **meta,
        "gold": gold,
        "joint_flag": joint_flag,
        "joint_flag_name": JOINT_FLAG,
        "started": now_label(),
        "arm": "official_local_fate_verified",
        "not_official_leaderboard": True,
    }
    t0 = time.perf_counter()
    try:
        body = run_official_ask(
            ev,
            workspace_id=str(meta.get("workspace_id") or meta.get("id")),
            title=str(meta.get("title") or meta.get("id")),
            text=text,
            question=question,
        )
        rec.update({
            "status": "completed",
            "seconds": round(time.perf_counter() - t0, 3),
            "ended": now_label(),
            "output": body.get("answer") or body.get("output") or "",
            "decision": body.get("decision"),
            "reason": body.get("reason"),
            "trace": compact_body(body),
        })
    except Exception as exc:
        rec.update({
            "status": "error",
            "seconds": round(time.perf_counter() - t0, 3),
            "ended": now_label(),
            "error": f"{type(exc).__name__}: {exc}",
            "output": "",
            "decision": None,
            "reason": None,
        })
    return rec


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    traces = OUT / "traces"
    traces.mkdir(exist_ok=True)
    if not health():
        raise SystemExit("llama-server health check failed at http://127.0.0.1:18082; not starting items")
    apply_isolated_env()
    from valhalla_server.model_binding import bind_local, status, health as head_health
    bind_local(model=MODEL, base_url=BASE_URL, protocol="openai_compatible")
    if not head_health():
        raise SystemExit("bound model health failed after bind_local")
    report = {
        "title": "Choice-signal and temporary joint-strength 3+3 smoke",
        "not_official_longbench_or_published_ruler": True,
        "require_complete_verification": True,
        "actual_n_ctx": 32768,
        "started": now_label(),
        "binding": status(),
        "choice_items": [],
        "ruler_items": [],
    }
    # --- 3 selection-type items; flag OFF (product path) ---
    set_joint_flag(False)
    for item_id in CHOICE_LB_IDS:
        item = load_longbench_item(item_id)
        question = (
            "Answer the multiple-choice question using only the document. "
            "Reply with a single letter A, B, C, or D.\n"
            f"Question: {item['question']}\n"
            f"A. {item['choice_A']}\nB. {item['choice_B']}\nC. {item['choice_C']}\nD. {item['choice_D']}"
        )
        rec = run_item(
            {
                "group": "choice",
                "kind": "longbench_style",
                "id": item["id"],
                "domain": item.get("domain"),
                "workspace_id": "smoke-lb-" + item["id"],
                "title": "LongBench-style selection item",
            },
            text=item["context"],
            question=question,
            gold=item["answer"],
            joint_flag=False,
        )
        report["choice_items"].append(rec)
        (traces / f"choice-{item['id']}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[choice] {item['id']} status={rec['status']} decision={rec.get('decision')} reason={rec.get('reason')} secs={rec['seconds']}", flush=True)

    constructed = constructed_stem_item()
    rec = run_item(
        {
            "group": "choice",
            "kind": constructed["kind"],
            "id": constructed["id"],
            "scheme_expected": constructed["scheme_expected"],
            "workspace_id": "smoke-" + constructed["id"],
            "title": "Constructed 甲乙丙丁 selection item",
            "note": constructed["note"],
        },
        text=constructed["context"],
        question=constructed["question"],
        gold=constructed["gold"],
        joint_flag=False,
    )
    report["choice_items"].append(rec)
    (traces / f"choice-{constructed['id']}.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[choice] {constructed['id']} status={rec['status']} decision={rec.get('decision')} reason={rec.get('reason')} secs={rec['seconds']}", flush=True)

    # --- 3 official RULER abstain items; flag ON (temporary capture strengthen) ---
    set_joint_flag(True)
    for spec in RULER_ITEMS:
        item = load_ruler_item(spec["band"], spec["task"], spec["index"])
        question = "According to the document, provide only the answer required by its question. Do not add explanation."
        ident = f"{spec['band']}-{spec['task']}-{spec['index']}"
        rec = run_item(
            {
                "group": "ruler",
                "kind": "official_ruler_completed_abstain_item",
                "id": ident,
                "band": spec["band"],
                "task": spec["task"],
                "index": spec["index"],
                "family": spec["family"],
                "workspace_id": f"smoke-ruler-{ident}",
                "title": f"Official RULER {spec['task']} band {spec['band']}",
            },
            text=item.get("input") or "",
            question=question,
            gold=item.get("outputs") or [],
            joint_flag=True,
        )
        report["ruler_items"].append(rec)
        (traces / f"ruler-{ident}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[ruler] {ident} status={rec['status']} decision={rec.get('decision')} reason={rec.get('reason')} secs={rec['seconds']}", flush=True)

    set_joint_flag(False)
    report["ended"] = now_label()
    summary_path = OUT / "smoke_summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
