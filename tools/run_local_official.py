"""Latest local official Boost entry: one bound model, Fate included.

Official Boost uses exactly one model — the locally attached LM via
model_binding.bind_local. Fate is a Boost component and runs on that same
model (bound_fate probes + fate_coverage.verify + scheduled writer). This
runner does not materialize or start valhalla-fused-v1 / unified-core-v1,
does not call app.serve(), and does not purge any cache.

  python tools/run_local_official.py --example-local-24b --official-fate
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "local-official-24b-fate-20261126"
DEFAULT_CACHE = ROOT / "runtime" / ".cache"
OLD_ISOLATED = ROOT / "output" / "eval-boost-p0p1-20261126" / "isolated-cache"
T46_CACHE = ROOT / "output" / "local-official-fate-20261126" / "isolated-cache"
EXAMPLE_LOCAL_MODEL = "mistral-24b-valhalla-q4"
EXAMPLE_LOCAL_BASE_URL = "http://127.0.0.1:18082/v1"
FIXTURES = ROOT / "output" / "eval-boost-p0p1-20261126" / "fixtures"
DEFAULT_CACHE_FILES = 19
DEFAULT_CACHE_BYTES = 3996011562
TZ = ZoneInfo("Asia/Taipei")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def now_label() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %Z")


def cache_fingerprint(path: Path) -> dict:
    out = {"path": str(path), "exists": path.exists(), "file_count": 0, "bytes": 0}
    if not path.exists():
        return out
    for root, dirs, files in os.walk(path):
        for name in files:
            fp = Path(root) / name
            try:
                out["bytes"] += fp.stat().st_size
                out["file_count"] += 1
            except OSError:
                continue
    return out


def port_open(port: int) -> bool:
    sock = socket.socket()
    sock.settimeout(1)
    try:
        sock.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def gpu_csv() -> str:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu", "--format=csv"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        return (completed.stdout or completed.stderr or "").strip()
    except Exception as exc:
        return f"error: {exc}"


def process_inventory() -> dict:
    # Names only; do not inspect weights or command lines that may include paths to them.
    wanted = ("llama-server", "valhalla_base", "python")
    rows = []
    try:
        completed = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        for line in (completed.stdout or "").splitlines():
            parts = [p.strip().strip('"') for p in line.split(",")]
            if len(parts) >= 2 and any(name.lower() in parts[0].lower() for name in wanted):
                rows.append({"image": parts[0], "pid": parts[1], "mem": parts[-1] if parts else None})
    except Exception as exc:
        rows.append({"error": str(exc)})
    return {"when": now_label(), "rows": rows}


def _load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_grade():
    path = ROOT / "output" / "eval-boost-p0p1-20261126" / "rescore_v2.py"
    spec = importlib.util.spec_from_file_location("score_v2_frozen", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def serialize_line(rec: dict) -> str:
    parts = [f"source_id={rec['source_id']}", f"authority={rec['authority']}", f"effective_date={rec['effective_date']}"]
    if rec.get("supersedes"):
        parts.append(f"supersedes={rec['supersedes']}")
    parts.append(rec["text"])
    return " | ".join(parts)


def _is_window_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "http 400" in text or "context-window" in text or "n_ctx" in text or "context size" in text


def apply_isolated_env(out_dir: Path) -> None:
    # Safety fence only: never point cache at default or old isolated caches.
    # Official path must not materialize or start an engine in this directory.
    cache = (out_dir / "safety-cache").resolve()
    default = DEFAULT_CACHE.resolve()
    old = OLD_ISOLATED.resolve()
    t46 = T46_CACHE.resolve()
    if cache in {default, old, t46}:
        raise SystemExit("refusing to point VALHALLA_CACHE at a protected cache")
    cache.mkdir(parents=True, exist_ok=True)
    data = out_dir / "isolated-data"
    data.mkdir(parents=True, exist_ok=True)
    os.environ["VALHALLA_CACHE"] = str(cache)
    os.environ["VALHALLA_SESSION_DB"] = str(data / "sessions.db")
    os.environ["VALHALLA_TENANCY_DB"] = str(data / "tenancy.db")
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")


def bind_example_or_args(args):
    from valhalla_server.model_binding import bind_local, unbind, status
    model = args.model
    base_url = args.base_url
    if args.example_local_24b or (model is None and base_url is None):
        model = model or EXAMPLE_LOCAL_MODEL
        base_url = base_url or EXAMPLE_LOCAL_BASE_URL
    unbind()
    bind_local(model=model, base_url=base_url, protocol=args.protocol)
    return status()


def run_official_fate_p0(out_dir: Path, args) -> dict:
    from valhalla_server import bound_fate, evidence, evidence_completion
    from valhalla_server.model_binding import health as head_health, status

    # Instrument the official writer so scheduled 24B answer calls are visible
    # separately from Fate probe calls.
    writer_log = []
    orig = evidence_completion._local_request

    def wrapped(record, *, policy, system, schema, max_tokens):
        entry = {
            "at": now_label(),
            "purpose": "official_writer",
            "policy": policy,
            "max_tokens": max_tokens,
            "binding": status(),
            "question_preview": (record or {}).get("question", "")[:160] if isinstance(record, dict) else "",
        }
        t0 = time.perf_counter()
        try:
            proposal = orig(record, policy=policy, system=system, schema=schema, max_tokens=max_tokens)
            entry["ok"] = True
            entry["seconds"] = round(time.perf_counter() - t0, 3)
            entry["decision"] = proposal.get("decision") if isinstance(proposal, dict) else None
            entry["usage"] = proposal.get("usage") if isinstance(proposal, dict) else None
            entry["model"] = (status() or {}).get("model")
            entry["base_url"] = (status() or {}).get("base_url")
            writer_log.append(entry)
            return proposal
        except Exception as exc:
            entry["ok"] = False
            entry["seconds"] = round(time.perf_counter() - t0, 3)
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["window_limit"] = _is_window_error(exc)
            writer_log.append(entry)
            raise

    evidence_completion._local_request = wrapped
    bound_fate.drain_calls()

    questions = _load_jsonl(FIXTURES / "model_visible" / "questions.jsonl")
    if getattr(args, "limit", 0):
        questions = questions[: args.limit]
    corpus = _load_jsonl(FIXTURES / "model_visible" / "corpus.jsonl")
    golds = {row["question_id"]: row for row in _load_jsonl(FIXTURES / "evaluator_only" / "gold.jsonl")}
    legal_ids = {row["source_id"] for row in corpus}
    lines = [serialize_line(row) for row in corpus]
    score_mod = _load_grade()

    items = []
    for question in questions:
        qid = question["question_id"]
        before_writer = len(writer_log)
        before_probes = len(bound_fate.peek_calls())
        t0 = time.perf_counter()
        rec = {
            "question_id": qid,
            "question": question["question"],
            "arm": "official_local_bound_fate_ask",
            "policy": "fate_verified",
            "require_complete_verification": True,
        }
        try:
            key = evidence.workspace_key("local", qid, "workspace")
            document = evidence.parse_document({
                "title": "P0 operations register",
                "version": "2026-11-26-p0",
                "effective_date": "2026-11-26",
                "text": "\n".join(lines),
            })
            # folder is unused on the bound official path; do not pass a fused checkpoint.
            evidence.activate(key, None, document)
            body = evidence.ask(key, None, question["question"])
            elapsed = round(time.perf_counter() - t0, 3)
            writer_calls = writer_log[before_writer:]
            probe_calls = bound_fate.peek_calls()[before_probes:]
            window = (
                any(call.get("window_limit") for call in writer_calls)
                or any(call.get("window_limit") for call in probe_calls)
                or body.get("window_limit")
            )
            if window and not (body.get("decision") in {"answer", "abstain"} and not any(c.get("window_limit") for c in writer_calls + probe_calls if not c.get("ok"))):
                # A completed Fate abstain/answer after successful probes is scored
                # normally even if some split retry saw a window and recovered.
                if any((not call.get("ok") and call.get("window_limit")) for call in writer_calls):
                    status_name = "capacity_blocked"
                elif any((not call.get("ok") and call.get("window_limit")) for call in probe_calls) and not probe_calls:
                    status_name = "capacity_blocked"
                else:
                    status_name = "completed"
            else:
                status_name = "completed"
            # If a probe window aborted the item, the except branch records it.
            rec.update({
                "status": status_name,
                "seconds": elapsed,
                "decision": body.get("decision"),
                "reason": body.get("reason"),
                "output": body.get("answer") or "",
                "engine_decision": body.get("engine_decision"),
                "engine_reason": body.get("engine_reason"),
                "fate_coverage": body.get("fate_coverage"),
                "step_correction": body.get("step_correction"),
                "model_binding": body.get("model_binding"),
                "probe_backend": body.get("probe_backend") or "bound_model",
                "citations": body.get("citations") or ([] if not body.get("citation") else [body.get("citation")]),
                "raw_result": body,
                "attempted_24b_writer": bool(writer_calls),
                "reached_24b_writer": any(call.get("ok") for call in writer_calls),
                "writer_calls": writer_calls,
                "fate_probe_calls": probe_calls,
                "fate_ran": isinstance(body.get("fate_coverage"), dict),
                "fate_used_24b": bool(probe_calls) and all(
                    (call.get("reported_model") or call.get("model")) == "mistral-24b-valhalla-q4"
                    and str(call.get("base_url") or "").startswith("http://127.0.0.1:18082")
                    for call in probe_calls
                ),
            })
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 3)
            writer_calls = writer_log[before_writer:]
            probe_calls = bound_fate.peek_calls()[before_probes:]
            window = _is_window_error(exc) or any(call.get("window_limit") for call in writer_calls + probe_calls)
            rec.update({
                "status": "capacity_blocked" if window else "transport_error",
                "seconds": elapsed,
                "decision": None,
                "reason": f"{type(exc).__name__}: {exc}",
                "output": "",
                "attempted_24b_writer": bool(writer_calls),
                "reached_24b_writer": any(call.get("ok") for call in writer_calls),
                "writer_calls": writer_calls,
                "fate_probe_calls": probe_calls,
                "fate_ran": bool(probe_calls),
                "fate_used_24b": bool(probe_calls) and all(
                    (call.get("reported_model") or call.get("model")) == "mistral-24b-valhalla-q4"
                    for call in probe_calls
                ),
                "error": f"{type(exc).__name__}: {exc}",
                "citations": [],
                "raw_result": {},
            })
        gold = golds[qid]
        rec["gold_decision"] = gold["decision"]
        rec["gold_aliases"] = gold.get("answer_aliases") or []
        rec["gold_required_source_ids"] = gold.get("required_source_ids") or []
        rec["gold_category"] = gold.get("category")
        rec["grade"] = score_mod.grade({
            "status": rec["status"],
            "gold_decision": rec["gold_decision"],
            "gold_aliases": rec["gold_aliases"],
            "gold_required_source_ids": rec["gold_required_source_ids"],
            "output": rec.get("output") or "",
            "decision": rec.get("decision"),
            "citations": rec.get("citations"),
            "raw_result": rec.get("raw_result") or {},
        }, legal_ids)
        items.append(rec)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "official_fate_progress.json").write_text(
            json.dumps({"done": len(items), "items": items}, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        print(
            f"[{len(items)}/{len(questions)}] {qid} status={rec.get('status')} "
            f"decision={rec.get('decision')} reason={rec.get('reason')} "
            f"fate={rec.get('fate_ran')} fate_24b={rec.get('fate_used_24b')} "
            f"probes={len(rec.get('fate_probe_calls') or [])} "
            f"writer={rec.get('reached_24b_writer')} sec={rec.get('seconds')}",
            flush=True,
        )

    def pack(subset, graded_only=False):
        rows = [row for row in subset if row["grade"].get("scored")] if graded_only else subset
        n = len(rows)
        correct = sum(1 for row in rows if row["grade"].get("task_correct"))
        return {
            "n": n,
            "task_correct": correct,
            "accuracy": (correct / n) if n else None,
            "window_limit": sum(1 for row in subset if "window_limit" in (row["grade"].get("flags") or [])),
            "transport_error": sum(1 for row in subset if row.get("status") == "transport_error"),
            "fate_ran": sum(1 for row in subset if row.get("fate_ran")),
            "fate_used_24b": sum(1 for row in subset if row.get("fate_used_24b")),
            "attempted_24b_writer": sum(1 for row in subset if row.get("attempted_24b_writer")),
            "reached_24b_writer": sum(1 for row in subset if row.get("reached_24b_writer")),
        }

    answers = [row for row in items if row["gold_decision"] == "answer"]
    abstains = [row for row in items if row["gold_decision"] == "abstain"]
    reasons = {}
    for row in items:
        key = row.get("reason") or row.get("status")
        reasons[key] = reasons.get(key, 0) + 1
    all_probes = bound_fate.peek_calls()
    summary = {
        "score_version": "v2_window",
        "n": len(items),
        "ordinary_accuracy_excluding_window": pack(items, graded_only=True),
        "gold_answer_excluding_window": pack(answers, graded_only=True),
        "gold_abstain_excluding_window": pack(abstains, graded_only=True),
        "all_items": pack(items, graded_only=False),
        "reasons": reasons,
        "writer_calls_total": len(writer_log),
        "fate_probe_calls_total": len(all_probes),
        "fate_probe_usage_totals": {
            "prompt_tokens": sum(int((c.get("usage") or {}).get("prompt_tokens") or 0) for c in all_probes),
            "completion_tokens": sum(int((c.get("usage") or {}).get("completion_tokens") or 0) for c in all_probes),
            "total_tokens": sum(int((c.get("usage") or {}).get("total_tokens") or 0) for c in all_probes),
        },
        "note": (
            "Official local Fate-scheduled path on the one bound 24B. "
            "Fate probes use model_binding.complete; the writer is only called "
            "when Fate releases a proposal. require_complete_verification=True. "
            "n_ctx is not raised. This is not native ValhallaBase hidden-state "
            "forward and does not start a 0.5B engine."
        ),
    }
    compact = []
    for row in items:
        facets = ((row.get("fate_coverage") or {}).get("facets") or [])
        compact.append({
            "question_id": row["question_id"],
            "status": row["status"],
            "seconds": row["seconds"],
            "gold_decision": row["gold_decision"],
            "gold_category": row["gold_category"],
            "pred_decision": row["grade"].get("pred_decision"),
            "task_correct": row["grade"].get("task_correct"),
            "flags": row["grade"].get("flags"),
            "reason": row.get("reason"),
            "engine_decision": row.get("engine_decision"),
            "engine_reason": row.get("engine_reason"),
            "fate_facets": len(facets),
            "fate_ran": row.get("fate_ran"),
            "fate_used_24b": row.get("fate_used_24b"),
            "probe_calls": len(row.get("fate_probe_calls") or []),
            "probe_tokens": sum(int((c.get("usage") or {}).get("total_tokens") or 0) for c in (row.get("fate_probe_calls") or [])),
            "attempted_24b_writer": row.get("attempted_24b_writer"),
            "reached_24b_writer": row.get("reached_24b_writer"),
            "output_preview": (row.get("output") or "")[:160],
        })
    payload = {
        "binding": status(),
        "entry": "tools/run_local_official.py --official-fate",
        "scheduler": "evidence.ask / bound_fate + _ask_fate_verified",
        "summary": summary,
        "items_compact": compact,
        "items": items,
        "writer_log": writer_log,
        "fate_probe_log": all_probes,
        "head_health": head_health(timeout=5),
        "engine_started": False,
        "materialized_fused": False,
    }
    (out_dir / "official_fate_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out_dir / "official_fate_summary.json").write_text(json.dumps({
        "binding": status(),
        "summary": summary,
        "items_compact": compact,
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Official local Boost: one bound model, Fate included.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--protocol", default="openai_compatible")
    parser.add_argument("--example-local-24b", action="store_true")
    parser.add_argument("--official-fate", action="store_true", help="Official Fate-scheduled activate+ask on frozen P0, bound 24B only")
    parser.add_argument("--limit", type=int, default=0, help="If >0, only the first N frozen P0 questions")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_isolated_env(out_dir)

    before = {
        "when": now_label(),
        "gpu": gpu_csv(),
        "ports": {str(p): port_open(p) for p in (18082, 18880, 18887, 18987)},
        "inventory": process_inventory(),
        "default_cache": cache_fingerprint(DEFAULT_CACHE),
        "old_isolated_cache": cache_fingerprint(OLD_ISOLATED),
        "t46_isolated_cache": cache_fingerprint(T46_CACHE),
        "safety_cache": cache_fingerprint(out_dir / "safety-cache"),
    }
    (out_dir / "before.json").write_text(json.dumps(before, indent=2), encoding="utf-8")

    from valhalla_server.model_binding import health as head_health

    report = {
        "when": now_label(),
        "gateway_started": False,
        "app_serve_called": False,
        "purge_stale_cache_called": False,
        "engine_started": False,
        "materialized_fused": False,
        "materialized_unified": False,
        "official_models": 1,
        "binding": bind_example_or_args(args),
        "health_24b": head_health(timeout=5),
    }
    if not report["health_24b"]:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 1
    if args.official_fate:
        payload = run_official_fate_p0(out_dir, args)
        report["official_fate_summary"] = payload["summary"]
        report["official_fate_items"] = payload["items_compact"]

    after = {
        "when": now_label(),
        "gpu": gpu_csv(),
        "ports": {str(p): port_open(p) for p in (18082, 18880, 18887, 18987)},
        "inventory": process_inventory(),
        "default_cache": cache_fingerprint(DEFAULT_CACHE),
        "old_isolated_cache": cache_fingerprint(OLD_ISOLATED),
        "t46_isolated_cache": cache_fingerprint(T46_CACHE),
        "safety_cache": cache_fingerprint(out_dir / "safety-cache"),
        "default_cache_unchanged": (
            before["default_cache"]["file_count"] == cache_fingerprint(DEFAULT_CACHE)["file_count"]
            and before["default_cache"]["bytes"] == cache_fingerprint(DEFAULT_CACHE)["bytes"]
        ),
        "old_isolated_unchanged": (
            before["old_isolated_cache"]["file_count"] == cache_fingerprint(OLD_ISOLATED)["file_count"]
            and before["old_isolated_cache"]["bytes"] == cache_fingerprint(OLD_ISOLATED)["bytes"]
        ),
        "24b_port_still_up": port_open(18082),
        "fate_engine_port_closed": not port_open(18987) and not port_open(18887),
    }
    report["after"] = after
    (out_dir / "after.json").write_text(json.dumps(after, indent=2), encoding="utf-8")
    (out_dir / "official_fate_run.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
