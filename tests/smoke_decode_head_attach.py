"""In-process smoke: attach the official writer decode head to 24B on 18082.

Does not start serve(), does not touch runtime caches, does not restart the
isolated gateway, and does not load a model into ValhallaBase. A llama.cpp
chat completion is not a native Fate hidden-state forward.

Usage (from the valhalla-server repo root, after setting PYTHONPATH=.):

    python tests/smoke_decode_head_attach.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Attach only via the new unified knobs for this smoke. Do not write .env.
os.environ["VALHALLA_DECODE_HEAD_URL"] = "http://127.0.0.1:18082/v1/chat/completions"
os.environ["VALHALLA_DECODE_HEAD_MODEL"] = "mistral-24b-valhalla-q4"

from valhalla_server import decode_head  # noqa: E402
from valhalla_server.evidence_completion import _local_request  # noqa: E402

OUT = ROOT / "output" / "adaptive-decode-head-smoke-20261126"
TINY_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string"},
        "answer": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["decision", "answer", "sources"],
    "additionalProperties": False,
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "attach": decode_head.settings(),
        "note": (
            "Valhalla-modified 24B on 18082; llama.cpp chat is not native Fate "
            "forward. Default fate_verified policy was not changed."
        ),
        "steps": {},
    }
    # Do not dump environment or secrets.
    report["attach"].pop("config_path", None)

    t0 = time.time()
    healthy = decode_head.health(timeout=5)
    report["steps"]["health"] = {"ok": healthy, "seconds": round(time.time() - t0, 3)}
    if not healthy:
        report["result"] = "failed"
        report["reason"] = "decode head /health was not 200 on 18082"
        (OUT / "smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 1

    t1 = time.time()
    try:
        body = decode_head.chat_completions({
            "messages": [
                {"role": "system", "content": "Reply with a single word."},
                {"role": "user", "content": "Say ready."},
            ],
            "temperature": 0,
            "max_tokens": 16,
            "stream": False,
        }, timeout=60)
        text = decode_head.message_text(body).strip()
        report["steps"]["tiny_chat"] = {
            "ok": bool(text),
            "seconds": round(time.time() - t1, 3),
            "text": text[:200],
            "usage": body.get("usage"),
            "model": body.get("model"),
        }
    except Exception as exc:
        report["steps"]["tiny_chat"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        report["result"] = "failed"
        (OUT / "smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 1

    t2 = time.time()
    try:
        proposal = _local_request(
            {
                "question": "What is the codename?",
                "primary": "AUR-7",
                "candidates": [{"id": 0, "text": "Project Aurora's internal codename is AUR-7."}],
            },
            policy="smoke_attach",
            system=(
                "Return JSON only. Use decision=complete, cite source 0, and "
                "set answer to the codename from the evidence."
            ),
            schema=TINY_SCHEMA,
            max_tokens=80,
        )
        report["steps"]["official_local_request"] = {
            "ok": isinstance(proposal, dict) and bool(proposal),
            "seconds": round(time.time() - t2, 3),
            "proposal": proposal,
        }
    except Exception as exc:
        report["steps"]["official_local_request"] = {
            "ok": False,
            "seconds": round(time.time() - t2, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }

    chat_ok = report["steps"]["tiny_chat"].get("ok")
    writer_ok = report["steps"]["official_local_request"].get("ok")
    report["result"] = "passed" if chat_ok and writer_ok else ("partial" if chat_ok else "failed")
    (OUT / "smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("wrote", OUT / "smoke.json")
    return 0 if report["result"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
