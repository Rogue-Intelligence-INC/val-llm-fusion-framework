#!/usr/bin/env python3
"""Over-window experiment: full dump fails; Fate signal-feed ask may answer.

Valhalla keeps the whole corpus as a signal field. Bound-model n_ctx is never
raised. Fate probes batch over lines; the LLM only sees Fate-nominated feeds.
This runner contrasts:
  A) raw chat/completions with the full document (expect context reject)
  B) evidence.activate + evidence.ask (signal path)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
NEEDLE = "ORBIT-77491"
NEEDLE_LINE = f"Maintenance log: the vault code is {NEEDLE}."
QUESTION = "What is the vault code stated in the maintenance log? Reply with the code only."


def _http_json(url: str, payload: dict, timeout: float = 120.0) -> tuple[int, dict]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return int(resp.status), body if isinstance(body, dict) else {"raw": body}
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8"))
        except Exception:
            detail = {"error": str(exc)}
        return int(exc.code), detail if isinstance(detail, dict) else {"error": str(exc)}


def build_corpus(*, filler_lines: int, needle_at: float) -> list[str]:
    lines: list[str] = []
    insert_at = max(0, min(filler_lines, int(filler_lines * needle_at)))
    for i in range(filler_lines):
        if i == insert_at:
            lines.append(NEEDLE_LINE)
        # Keep filler lexically far from the ask (no vault/code/maintenance).
        lines.append(
            f"Filler block {i:05d}: warehouse shelf note about crate {i} and lot "
            f"L{i % 997}-{(i * 13) % 10007}; routine inventory only."
        )
    if NEEDLE_LINE not in lines:
        lines.append(NEEDLE_LINE)
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--profile", default=os.environ.get("VALHALLA_MODEL_PROFILE") or "official")
    parser.add_argument("--filler-lines", type=int, default=12000)
    parser.add_argument("--needle-at", type=float, default=0.72)
    parser.add_argument("--prompt-budget", type=int, default=30000)
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update({
        "VALHALLA_TEST_LIFT_INGEST_CAP": "1",
        "VALHALLA_TEST_PROMPT_TOKEN_BUDGET": str(args.prompt_budget),
        "VALHALLA_TEST_MAX_LINES_PER_BATCH": "512",
        "VALHALLA_TEST_JOINT_SIGNAL_STRENGTHEN": "0",
        "VALHALLA_TEST_DISABLE_FACETS": "1",
        "VALHALLA_CACHE": str(out / "isolated-cache"),
        "VALHALLA_SESSION_DB": str(out / "sessions.db"),
        "VALHALLA_TENANCY_DB": str(out / "tenancy.db"),
        "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "VALHALLA_MODEL_PROFILE": args.profile,
    })
    (out / "isolated-cache").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT))

    from valhalla_server import model_binding, evidence, internal
    from valhalla_server.sessions import SessionStore

    model_binding.bind_profile(args.profile)
    if not model_binding.health():
        raise SystemExit(f"bound model unavailable: {model_binding.status()}")
    status = model_binding.status() or {}
    base = str(status.get("base_url") or "").rstrip("/")
    model = status.get("model")

    corpus = build_corpus(filler_lines=args.filler_lines, needle_at=args.needle_at)
    full_text = "\n".join(corpus)
    tokens_est = model_binding.token_count(full_text)
    report: dict = {
        "profile": args.profile,
        "binding": status,
        "filler_lines": args.filler_lines,
        "needle": NEEDLE,
        "needle_line": NEEDLE_LINE,
        "corpus_lines": len(corpus),
        "corpus_chars": len(full_text),
        "corpus_tokens_est": tokens_est,
        "question": QUESTION,
        "architecture": {
            "full_dump": "single chat prompt with entire corpus",
            "valhalla": "activate full corpus; Fate batch-probes; LLM sees signal feed only",
        },
    }

    # --- Arm A: naive full dump ---
    t0 = time.perf_counter()
    code, body = _http_json(
        f"{base}/chat/completions",
        {
            "model": model,
            "temperature": 0,
            "max_tokens": 64,
            "messages": [
                {"role": "system", "content": "Answer from the document only."},
                {"role": "user", "content": f"DOCUMENT:\n{full_text}\n\nQUESTION:\n{QUESTION}"},
            ],
        },
        timeout=180.0,
    )
    arm_a = {
        "status_code": code,
        "seconds": round(time.perf_counter() - t0, 3),
        "ok": code == 200,
        "error_type": (body.get("error") or {}).get("type") if isinstance(body.get("error"), dict) else body.get("error"),
        "message": (
            ((body.get("error") or {}).get("message") if isinstance(body.get("error"), dict) else None)
            or (body.get("choices") or [{}])[0].get("message", {}).get("content")
        ),
    }
    arm_a["exceeded_context"] = code == 400 and "context" in str(arm_a.get("message") or "").lower()
    report["arm_a_full_dump"] = arm_a

    # --- Arm B: Valhalla signal feed ---
    store = SessionStore(out / "sessions.db")
    internal.configure_store(store)
    t1 = time.perf_counter()
    try:
        workspace = evidence.workspace_key("overwindow", "signal-feed", "workspace")
        doc = evidence.parse_document({
            "title": "overwindow-signal-feed",
            "version": "v1",
            "text": full_text,
        })
        evidence.activate(workspace, None, doc)
        result = evidence.ask(workspace, None, QUESTION)
        answer = str(result.get("answer") or "")
        arm_b = {
            "seconds": round(time.perf_counter() - t1, 3),
            "decision": result.get("decision"),
            "reason": result.get("reason"),
            "answer": answer,
            "citations": len(result.get("citations") or []),
            "needle_in_answer": NEEDLE in answer,
            "window_error": False,
            "fate_answer_set": result.get("fate_answer_set"),
            "writer_cancelled": result.get("writer_cancelled"),
        }
        (out / "ask_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        arm_b = {
            "seconds": round(time.perf_counter() - t1, 3),
            "error_type": type(exc).__name__,
            "error": msg,
            "window_error": "n_ctx" in msg.lower() or "context" in msg.lower(),
            "needle_in_answer": False,
        }
    finally:
        internal.configure_store(None)
        store.close()
    report["arm_b_valhalla_signal_feed"] = arm_b
    report["verdict"] = {
        "full_dump_blocked_by_window": bool(arm_a.get("exceeded_context") or not arm_a.get("ok")),
        "signal_feed_answered_needle": bool(arm_b.get("needle_in_answer")),
        "signal_feed_completed_without_window_error": not bool(arm_b.get("window_error")),
        "supports_overwindow_via_signals": bool(
            (arm_a.get("exceeded_context") or not arm_a.get("ok"))
            and arm_b.get("needle_in_answer")
            and not arm_b.get("window_error")
        ),
    }
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("REPORT " + str(out / "summary.json"), flush=True)
    print("VERDICT " + json.dumps(report["verdict"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
