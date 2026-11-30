#!/usr/bin/env python3
"""Targeted official-path smoke for fuzzy complementarity/gravity, with token accounting.

Not a leaderboard and not an official LongBench or published-band RULER claim.
require_complete_verification stays True. Official dumps are read-only.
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
OUT = ROOT / "output" / "fuzzy-gravity-smoke-20261127"
LB_DATA = ROOT / "output" / "official-industry-20261126" / "longbench-v2" / "data.json"
DEFAULT_CACHE = (ROOT / "runtime" / ".cache").resolve()
OLD_ISOLATED = (ROOT / "output" / "eval-boost-p0p1-20261126" / "isolated-cache").resolve()
TZ = ZoneInfo("Asia/Shanghai")
MODEL = "mistral-24b-valhalla-q4"
BASE_URL = "http://127.0.0.1:18082/v1"
SERVER = "http://127.0.0.1:18082"
LB_ID = "66ec356a821e116aacb1c22b"  # recent smoke: thought A vs probe C, gold C

USAGE_LOG: list[dict] = []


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
    os.environ["VALHALLA_TEST_JOINT_SIGNAL_STRENGTHEN"] = "0"
    return cache


def health() -> bool:
    try:
        with urllib.request.urlopen(SERVER + "/health", timeout=3) as resp:
            return resp.status == 200
    except OSError:
        return False


def install_usage_hook():
    from valhalla_server import model_binding
    original = model_binding.complete

    def wrapped(messages, *args, **kwargs):
        t0 = time.perf_counter()
        # Desktop GPU load on this machine made the default 50s client timeout
        # abort mid-decode. This wrapper is test-process only; official defaults
        # stay at 50s.
        kwargs.setdefault('timeout', 180.0)
        completion = original(messages, *args, **kwargs)
        usage = dict(completion.usage or {}) if getattr(completion, "usage", None) else {}
        prompt = int(usage.get("prompt_tokens") or 0)
        comp = int(usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + comp))
        role = "unknown"
        try:
            system = ""
            if messages and isinstance(messages[0], dict):
                system = messages[0].get("content") or ""
            if "jointly inspect a question and evidence lines" in system:
                role = "choice_or_signal_probe"
            elif "Write the answer yourself from those passages" in system or "Valhalla supplies the external passages" in system:
                role = "writer"
            elif "You select evidence for an answer" in system:
                role = "evidence_complete"
            else:
                role = "fate_or_other_probe"
        except Exception:
            role = "unknown"
        USAGE_LOG.append({
            "role": role,
            "prompt_tokens": prompt,
            "completion_tokens": comp,
            "total_tokens": total,
            "seconds": round(time.perf_counter() - t0, 3),
        })
        return completion

    model_binding.complete = wrapped
    return original


def usage_totals(entries: list[dict]) -> dict:
    out = {
        "calls": len(entries),
        "prompt_tokens": sum(item.get("prompt_tokens") or 0 for item in entries),
        "completion_tokens": sum(item.get("completion_tokens") or 0 for item in entries),
        "total_tokens": sum(item.get("total_tokens") or 0 for item in entries),
        "seconds": round(sum(item.get("seconds") or 0 for item in entries), 3),
        "by_role": {},
    }
    roles = {}
    for item in entries:
        bucket = roles.setdefault(item.get("role") or "unknown", {
            "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        })
        bucket["calls"] += 1
        bucket["prompt_tokens"] += item.get("prompt_tokens") or 0
        bucket["completion_tokens"] += item.get("completion_tokens") or 0
        bucket["total_tokens"] += item.get("total_tokens") or 0
    out["by_role"] = roles
    writer_like = {"writer", "evidence_complete"}
    writer = [item for item in entries if item.get("role") in writer_like]
    out["writer_or_complete_only"] = {
        "calls": len(writer),
        "prompt_tokens": sum(item.get("prompt_tokens") or 0 for item in writer),
        "completion_tokens": sum(item.get("completion_tokens") or 0 for item in writer),
        "total_tokens": sum(item.get("total_tokens") or 0 for item in writer),
        "note": "Closer to the Nov 20 metric: tokens on model requests that write or complete the answer, not Fate probes.",
    }
    out["all_bound_model_calls"] = {
        "calls": out["calls"],
        "prompt_tokens": out["prompt_tokens"],
        "completion_tokens": out["completion_tokens"],
        "total_tokens": out["total_tokens"],
        "note": "Later official-path metric: every model_binding.complete call, including Fate probes.",
    }
    return out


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
        "note": "Constructed 甲乙丙丁 item from the prior smoke. Not official LongBench/RULER.",
    }


def constructed_fuzzy_item() -> dict:
    # 甲 is lexically dominant (the badge word / 甲 repeats), but two complementary
    # clues (gate 3 + code 69007) jointly identify 乙.
    document = (
        "门岗日志多次提到「甲类巡检」和甲组值班表，甲这个字在页眉出现了三次。\n"
        "真正的记录是：09:10 在 3 号门核验的徽章编号是 69007。\n"
        "同一份附件写明：徽章 69007 分配给乙组，不分配给甲组。\n"
        "丙组负责食堂，当天不在 3 号门。丁组休息。"
    )
    question = (
        "根据文档，09:10 在 3 号门使用的徽章对应哪一选项？只依据文档作答。\n"
        "甲、甲组徽章\n"
        "乙、69007（乙组）\n"
        "丙、食堂编号\n"
        "丁、无法确定"
    )
    return {
        "id": "constructed-fuzzy-gate3-badge",
        "kind": "constructed_fuzzy_selection",
        "scheme_expected": "stem",
        "gold": "乙",
        "context": document,
        "question": question,
        "note": "Constructed fuzzy item: a lexically strong 甲 signal vs two complementary 乙 clues. Not official.",
    }


def pack_trace(body: dict) -> dict:
    coverage = body.get("fate_coverage") or {}
    completion = coverage.get("evidence_completion") or body.get("evidence_completion") or {}
    release = body.get("step_correction") or coverage.get("step_correction") or {}
    fuzzy = body.get("fuzzy_signals") or release.get("fuzzy_signals") or coverage.get("fuzzy_signals") or {}
    thought = (body.get("model_thought") or "").strip()
    suggested = (completion.get("answer") or completion.get("suggested_answer") or "").strip()
    steps = (release.get("steps") or [])
    step_thoughts = [
        (step.get("answer") or "").strip()
        for step in steps
        if step.get("action") == "model_thought" and (step.get("answer") or "").strip()
    ]
    intermediate = thought or suggested or (step_thoughts[0] if step_thoughts else "")
    final = (body.get("answer") or "").strip()
    decision = body.get("decision")
    if decision == "answer":
        status = "fate_kept_or_emitted" if (not intermediate or intermediate == final or final in intermediate or intermediate in final) else "fate_rewrote_intermediate"
    else:
        status = "fate_dropped_intermediate" if intermediate else "no_intermediate_answer_recorded"
    return {
        "decision": body.get("decision"),
        "reason": body.get("reason"),
        "answer": body.get("answer"),
        "model_thought": body.get("model_thought"),
        "choice_signals": body.get("choice_signals") or release.get("choice_signals"),
        "joint_signal_strength": body.get("joint_signal_strength") or release.get("joint_signal_strength"),
        "fuzzy_signals": fuzzy,
        "evidence_completion": {
            "status": completion.get("status"),
            "decision": completion.get("decision"),
            "reason": completion.get("reason"),
            "answer": completion.get("answer") or completion.get("suggested_answer"),
            "sources": completion.get("sources"),
        },
        "fate_coverage": {
            "decision": coverage.get("decision"),
            "reason": coverage.get("reason"),
            "sources": coverage.get("sources"),
            "pre_verify_fuzzy": coverage.get("pre_verify_fuzzy"),
            "joint_signal_strengthen": coverage.get("joint_signal_strengthen"),
            "facets": [
                {
                    "decision": part.get("decision"),
                    "reason": part.get("reason"),
                    "source_index": part.get("source_index"),
                    "methods": [check.get("method") for check in (part.get("checks") or [])],
                }
                for part in (coverage.get("facets") or [])
            ],
        },
        "fate_final": release.get("fate_final") or coverage.get("fate_final"),
        "intermediate": {
            "status": status,
            "thought": thought,
            "completion_suggested_answer": suggested,
            "step_thoughts": step_thoughts,
            "final_output": final,
        },
    }


def run_official(meta: dict, *, text: str, question: str, gold) -> dict:
    from valhalla_server import evidence as ev
    USAGE_LOG.clear()
    rec = {**meta, "gold": gold, "arm": "official_local_fate_verified", "started": now_label()}
    t0 = time.perf_counter()
    try:
        key = ev.workspace_key("local", str(meta.get("workspace_id") or meta.get("id")), "workspace")
        document = ev.parse_document({
            "title": str(meta.get("title") or meta.get("id")),
            "version": "2026-11-27-fuzzy-smoke",
            "effective_date": "2026-11-27",
            "text": text,
        })
        ev.activate(key, None, document)
        body = ev.ask(key, None, question)
        rec.update({
            "status": "completed",
            "seconds": round(time.perf_counter() - t0, 3),
            "ended": now_label(),
            "output": body.get("answer") or body.get("output") or "",
            "decision": body.get("decision"),
            "reason": body.get("reason"),
            "trace": pack_trace(body),
            "tokens": usage_totals(list(USAGE_LOG)),
        })
    except Exception as exc:
        rec.update({
            "status": "error",
            "seconds": round(time.perf_counter() - t0, 3),
            "ended": now_label(),
            "error": f"{type(exc).__name__}: {exc}",
            "output": "",
            "tokens": usage_totals(list(USAGE_LOG)),
        })
    return rec


def run_noboost(meta: dict, *, text: str, question: str, gold) -> dict:
    from valhalla_server.evidence_completion import local_answer
    USAGE_LOG.clear()
    rec = {**meta, "gold": gold, "arm": "bound_24b_no_official_boost", "not_the_product_score": True, "started": now_label()}
    lines = [line for line in (text or "").splitlines() if line.strip()] or [text or ""]
    candidates = [{"id": index, "text": line} for index, line in enumerate(lines)]
    t0 = time.perf_counter()
    try:
        proposal = local_answer(question, {"answer": None}, candidates)
        output = ""
        if isinstance(proposal, dict):
            output = proposal.get("answer") or ""
        rec.update({
            "status": "completed",
            "seconds": round(time.perf_counter() - t0, 3),
            "ended": now_label(),
            "output": output,
            "decision": (proposal or {}).get("decision") if isinstance(proposal, dict) else None,
            "proposal": proposal if isinstance(proposal, dict) else {"raw": str(proposal)},
            "tokens": usage_totals(list(USAGE_LOG)),
        })
    except Exception as exc:
        rec.update({
            "status": "error",
            "seconds": round(time.perf_counter() - t0, 3),
            "ended": now_label(),
            "error": f"{type(exc).__name__}: {exc}",
            "output": "",
            "tokens": usage_totals(list(USAGE_LOG)),
        })
    return rec


def item_specs() -> list[dict]:
    stem = constructed_stem_item()
    fuzzy = constructed_fuzzy_item()
    lb = load_longbench_item(LB_ID)
    lb_question = (
        "Answer the multiple-choice question using only the document. "
        "Reply with a single letter A, B, C, or D.\n"
        f"Question: {lb['question']}\n"
        f"A. {lb['choice_A']}\nB. {lb['choice_B']}\nC. {lb['choice_C']}\nD. {lb['choice_D']}"
    )
    return [
        {
            "id": stem["id"], "kind": stem["kind"], "gold": stem["gold"], "text": stem["context"],
            "question": stem["question"], "note": stem["note"], "title": "Constructed 甲乙丙丁",
            "workspace_id": "fuzzy-smoke-" + stem["id"],
        },
        {
            "id": fuzzy["id"], "kind": fuzzy["kind"], "gold": fuzzy["gold"], "text": fuzzy["context"],
            "question": fuzzy["question"], "note": fuzzy["note"], "title": "Constructed fuzzy 甲 vs 乙",
            "workspace_id": "fuzzy-smoke-" + fuzzy["id"],
        },
        {
            "id": lb["id"], "kind": "longbench_style", "gold": lb["answer"], "text": lb["context"],
            "question": lb_question, "note": "Recent official-path smoke LongBench-style item (gold C; prior thought A vs probe C).",
            "title": "LongBench-style selection item", "domain": lb.get("domain"),
            "workspace_id": "fuzzy-smoke-lb-" + lb["id"],
        },
    ]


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
    install_usage_hook()
    report = {
        "title": "Fuzzy complementarity/gravity official-path smoke with token accounting",
        "not_official_longbench_or_published_ruler": True,
        "require_complete_verification": True,
        "actual_n_ctx": 32768,
        "started": now_label(),
        "binding": status(),
        "token_metric_notes": {
            "all_bound_model_calls": "Later official metric: every model_binding.complete call, including Fate probes.",
            "writer_or_complete_only": "Closer to the 2026-11-20 evidence-gateway metric: tokens on answer-writing requests only.",
            "historical_api_savings": "VAL-LLM-BOOST-FRAMEWORK/docs/FATE_API_FEEDBACK_EVALUATION_20261120.md and tests/results/gemini_fate_feedback_2026-11-20.json: Valhalla+Gemini 1514 input tokens vs full-passage Gemini 3397 (~55% fewer). That metric counted external-model request input only.",
        },
        "official": [],
        "noboost_not_the_product_score": [],
    }
    specs = item_specs()
    for spec in specs:
        rec = run_official(spec, text=spec["text"], question=spec["question"], gold=spec["gold"])
        report["official"].append(rec)
        (traces / f"official-{spec['id']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        fuzzy = ((rec.get("trace") or {}).get("fuzzy_signals") or {})
        print(
            f"[official] {spec['id']} status={rec.get('status')} decision={rec.get('decision')} "
            f"reason={rec.get('reason')} fuzzy={fuzzy.get('is_fuzzy')} "
            f"tokens={((rec.get('tokens') or {}).get('all_bound_model_calls') or {}).get('total_tokens')} "
            f"secs={rec.get('seconds')}",
            flush=True,
        )
    for spec in specs:
        rec = run_noboost(spec, text=spec["text"], question=spec["question"], gold=spec["gold"])
        report["noboost_not_the_product_score"].append(rec)
        (traces / f"noboost-{spec['id']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[noboost] {spec['id']} status={rec.get('status')} decision={rec.get('decision')} "
            f"tokens={((rec.get('tokens') or {}).get('all_bound_model_calls') or {}).get('total_tokens')} "
            f"secs={rec.get('seconds')}",
            flush=True,
        )

    def arm_totals(rows, key):
        toks = [((row.get("tokens") or {}).get(key) or {}) for row in rows]
        return {
            "n": len(rows),
            "seconds_sum": round(sum(row.get("seconds") or 0 for row in rows), 3),
            "prompt_tokens": sum(item.get("prompt_tokens") or 0 for item in toks),
            "completion_tokens": sum(item.get("completion_tokens") or 0 for item in toks),
            "total_tokens": sum(item.get("total_tokens") or 0 for item in toks),
            "calls": sum(item.get("calls") or 0 for item in toks),
        }

    report["token_comparison"] = {
        "official_all_bound_model_calls": arm_totals(report["official"], "all_bound_model_calls"),
        "official_writer_or_complete_only": arm_totals(report["official"], "writer_or_complete_only"),
        "noboost_all_bound_model_calls": arm_totals(report["noboost_not_the_product_score"], "all_bound_model_calls"),
    }
    report["ended"] = now_label()
    path = OUT / "smoke_summary.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path}", flush=True)
    print("TOKEN COMPARISON", json.dumps(report["token_comparison"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
