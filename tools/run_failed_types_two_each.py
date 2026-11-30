#!/usr/bin/env python3
"""Replay previously-failed smoke types, 2 questions each.

Failed families from architecture-final-suite-20261128 prior arm:
  longbench choice, niah_single_2, cwe, vt.
Not a leaderboard. Official dumps are read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
LB_DATA = ROOT / "output" / "official-industry-20261126" / "longbench-v2" / "data.json"
RULER_DATA = ROOT / "output" / "official-unbounded-context-20261126" / "ruler" / "data"
TZ = ZoneInfo("Asia/Shanghai")

# Two LongBench choice ids (same shortlist as choice-signal smoke).
CHOICE_IDS = (
    "66ec356a821e116aacb1c22b",
    "66f2e0bc821e116aacb2bf37",
)
# Two indices each for the failed RULER families.
RULER_SPECS = (
    {"band": 32768, "task": "niah_single_2", "index": 0, "family": "niah"},
    {"band": 32768, "task": "niah_single_2", "index": 1, "family": "niah"},
    {"band": 4096, "task": "cwe", "index": 0, "family": "cwe"},
    {"band": 4096, "task": "cwe", "index": 1, "family": "cwe"},
    {"band": 4096, "task": "vt", "index": 0, "family": "vt"},
    {"band": 4096, "task": "vt", "index": 1, "family": "vt"},
)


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
    raise SystemExit(f"LongBench id not found: {item_id}")


def load_ruler_item(band: int, task: str, index: int) -> dict:
    path = RULER_DATA / f"band-{band}" / task / "validation.jsonl"
    if not path.is_file():
        raise SystemExit(f"RULER jsonl missing: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if index < 0 or index >= len(rows):
        raise SystemExit(f"RULER {band}/{task}/{index} out of range (n={len(rows)})")
    item = rows[index]
    item.setdefault("index", index)
    return item


def build_jobs() -> list[tuple[str, dict]]:
    jobs: list[tuple[str, dict]] = []
    for item_id in CHOICE_IDS:
        item = load_longbench_item(item_id)
        question = (
            "Answer the multiple-choice question using only the document. "
            "Reply with a single letter A, B, C, or D.\n"
            f"Question: {item['question']}\n"
            f"A. {item['choice_A']}\nB. {item['choice_B']}\nC. {item['choice_C']}\nD. {item['choice_D']}"
        )
        jobs.append(("choice", {
            "id": item["id"],
            "family": "longbench_choice",
            "gold": item["answer"],
            "text": item["context"],
            "question": question,
            "domain": item.get("domain"),
        }))
    for spec in RULER_SPECS:
        item = load_ruler_item(spec["band"], spec["task"], spec["index"])
        ident = f"{spec['band']}-{spec['task']}-{spec['index']}"
        jobs.append(("ruler", {
            "id": ident,
            "family": spec["family"],
            "band": spec["band"],
            "task": spec["task"],
            "index": spec["index"],
            "gold": item.get("outputs") or [],
            "text": item.get("input") or "",
            "question": (
                "According to the document, provide only the answer required by its question. "
                "Do not add explanation."
            ),
        }))
    return jobs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--prompt-budget", type=int, default=30000)
    parser.add_argument("--client-timeout", type=float, default=600)
    parser.add_argument("--disable-facets", action="store_true",
                        help="Optional: set VALHALLA_TEST_DISABLE_FACETS=1")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)

    env = {
        "VALHALLA_TEST_LIFT_INGEST_CAP": "1",
        "VALHALLA_TEST_PROMPT_TOKEN_BUDGET": str(args.prompt_budget),
        "VALHALLA_TEST_MAX_LINES_PER_BATCH": "512",
        "VALHALLA_TEST_JOINT_SIGNAL_STRENGTHEN": "0",
        "VALHALLA_CACHE": str(out / "isolated-cache"),
        "VALHALLA_SESSION_DB": str(out / "sessions.db"),
        "VALHALLA_TENANCY_DB": str(out / "tenancy.db"),
        "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    }
    if args.disable_facets:
        env["VALHALLA_TEST_DISABLE_FACETS"] = "1"
    else:
        os.environ.pop("VALHALLA_TEST_DISABLE_FACETS", None)
    os.environ.update(env)
    (out / "isolated-cache").mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ROOT))
    from valhalla_server import model_binding
    if model_binding.resolve() is None:
        profile = os.environ.get("VALHALLA_MODEL_PROFILE", "").strip()
        if profile:
            model_binding.bind_profile(profile)
        else:
            model_binding.bind_local(model="mistral-24b-valhalla-q4", base_url="http://127.0.0.1:18082/v1")
    if not model_binding.health():
        raise RuntimeError(f"Bound model is unavailable: {model_binding.status()}")

    jobs = build_jobs()
    calls: list[dict] = []
    active = {"id": None}
    original = model_binding.complete

    def tracked(messages, **kwargs):
        policy = ((kwargs.get("response_format") or {}).get("json_schema") or {}).get("name")
        entry = {
            "call": len(calls) + 1,
            "item": active["id"],
            "policy": policy,
            "status": "running",
            "usage": None,
        }
        if policy == "evidence_completion" and messages:
            entry["user_preview"] = str(messages[-1].get("content") or "")[:3000]
        calls.append(entry)
        start = time.perf_counter()
        print(f"CALL {entry['call']} {entry['item']} {entry['policy']}", flush=True)
        try:
            kwargs["timeout"] = args.client_timeout
            result = original(messages, **kwargs)
            entry.update(
                status="completed",
                usage=result.usage,
                reported_model=result.model,
                raw_preview=(result.text or "")[:400],
            )
            return result
        except Exception as exc:
            entry.update(status="error", error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            entry["seconds"] = round(time.perf_counter() - start, 3)
            with (out / "calls.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    model_binding.complete = tracked
    from valhalla_server import evidence, feature_flags, internal
    from valhalla_server.choice_signals import infer_choice_options, leading_option_from_text
    from valhalla_server.sessions import SessionStore

    store = SessionStore(out / "sessions.db")
    internal.configure_store(store)
    modules = [
        "evidence", "bound_fate", "choice_signals", "fuzzy_signals",
        "evidence_completion", "fate_step_correction", "fate_coverage",
        "structure_signal_field", "sequence_signals", "multi_strength",
        "feature_flags", "field_retrieval",
    ]
    report = {
        "started": datetime.now(TZ).isoformat(),
        "note": "Failed-type replay after multi-strength Fate integration",
        "families": ["longbench_choice", "niah", "cwe", "vt"],
        "per_family": 2,
        "facets_disabled": bool(args.disable_facets),
        "multi_strength": True,
        "binding": model_binding.status(),
        "arm": "official_model_and_fate_only",
        "mode": {
            "architecture": "natural_structure_field",
            "structure_field": feature_flags.enabled("VALHALLA_STRUCTURE_FIELD"),
            "field_retrieval": feature_flags.enabled("VALHALLA_FIELD_RETRIEVAL"),
            "skip_fate_probe": feature_flags.enabled("VALHALLA_SKIP_FATE_PROBE", default=False),
        },
        "benchmark_ingest_cap_lifted": True,
        "test_timeout_seconds": args.client_timeout,
        "test_prompt_budget": args.prompt_budget,
        "official_full_benchmark": False,
        "source_hashes": {
            str(Path("valhalla_server") / f"{name}.py"): sha256((ROOT / "valhalla_server" / f"{name}.py").read_bytes()).hexdigest()
            for name in modules
            if (ROOT / "valhalla_server" / f"{name}.py").is_file()
        },
        "items": [],
    }

    def save() -> None:
        usage = [x["usage"] for x in calls if isinstance(x.get("usage"), dict)]
        report["actual_calls"] = len(calls)
        report["completed_calls"] = sum(x["status"] == "completed" for x in calls)
        report["error_calls"] = sum(x["status"] == "error" for x in calls)
        report["reported_tokens"] = {
            k: sum(x.get(k, 0) for x in usage)
            for k in ["prompt_tokens", "completion_tokens", "total_tokens"]
        }
        report["calls_by_policy"] = dict(Counter(x["policy"] for x in calls))
        by_family: dict[str, dict] = {}
        for item in report["items"]:
            family = item.get("family") or "?"
            bucket = by_family.setdefault(family, {"n": 0, "correct": 0, "completed": 0, "error": 0})
            bucket["n"] += 1
            if item.get("status") == "completed":
                bucket["completed"] += 1
            if item.get("status") == "error":
                bucket["error"] += 1
            ok = item.get("strict_label_correct")
            if ok is None:
                ok = item.get("strict_set_correct")
            if ok:
                bucket["correct"] += 1
        report["by_family"] = by_family
        (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    try:
        for group, spec in jobs:
            active["id"] = spec["id"]
            before = len(calls)
            started = time.perf_counter()
            rec = {
                "id": spec["id"],
                "group": group,
                "family": spec["family"],
                "gold": spec["gold"],
                "input_sha256": sha256(spec["text"].encode()).hexdigest(),
            }
            for key in ("band", "task", "index", "domain"):
                if key in spec:
                    rec[key] = spec[key]
            try:
                workspace = evidence.workspace_key("replay", spec["id"], "workspace")
                doc = evidence.parse_document({
                    "title": spec["id"],
                    "version": "failed-types-two-each",
                    "text": spec["text"],
                })
                evidence.activate(workspace, None, doc)
                result = evidence.ask(workspace, None, spec["question"])
                answer = result.get("answer") or ""
                rec.update(
                    status="completed",
                    answer=answer,
                    decision=result.get("decision"),
                    reason=result.get("reason"),
                    model_thought=result.get("model_thought"),
                    citations=len(result.get("citations") or []),
                )
                reading = result.get("joint_readout") or {}
                rec["fuzzy_readout"] = bool(reading.get("is_fuzzy"))
                rec["field_reasons"] = (reading.get("field") or {}).get("reasons")
                if group == "choice":
                    options = infer_choice_options(spec["question"], doc["lines"])
                    answer_core = answer.split("\n\nWhy this option", 1)[0].split("\n\nWhy this answer", 1)[0]
                    thought_core = (result.get("model_thought") or "").split("\n\nWhy this option", 1)[0]
                    fin = result.get("selection_finalize") if isinstance(result.get("selection_finalize"), dict) else {}
                    rec["answer_label"] = fin.get("label") or leading_option_from_text(answer_core, options)
                    rec["thought_label"] = leading_option_from_text(thought_core, options)
                    rec["strict_label_correct"] = rec["answer_label"] == spec["gold"]
                else:
                    tokens = {s.casefold() for s in re.findall(r"[A-Za-z0-9_'-]+", answer)}
                    gold = {str(s).casefold() for s in spec["gold"]}
                    rec["gold_units_recalled"] = len(tokens & gold)
                    rec["gold_unit_count"] = len(gold)
                    rec["strict_set_correct"] = tokens == gold
                (out / (spec["id"] + ".json")).write_text(
                    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except Exception as exc:
                rec.update(status="error", error_type=type(exc).__name__, error=str(exc))
            rec.update(
                seconds=round(time.perf_counter() - started, 3),
                actual_calls=len(calls) - before,
                reported_tokens={
                    k: sum((x.get("usage") or {}).get(k, 0) for x in calls[before:])
                    for k in ["prompt_tokens", "completion_tokens", "total_tokens"]
                },
            )
            report["items"].append(rec)
            save()
            print("ITEM " + json.dumps(rec, ensure_ascii=False), flush=True)
    finally:
        report["ended"] = datetime.now(TZ).isoformat()
        save()
        internal.configure_store(None)
        store.close()
        model_binding.complete = original
    print("REPORT " + str(out / "summary.json"), flush=True)
    ok = len(report["items"]) == len(jobs) and all(x["status"] == "completed" for x in report["items"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
