"""In-process smoke: official binding interface attached to the current 24B.

Binds through valhalla_server.model_binding (not a llama.cpp client API) and
calls the official writer. Does not start serve(), does not touch runtime
caches, and does not restart the isolated gateway. A chat completion is not
a native Fate hidden-state forward.

Usage, from the valhalla-server repo root:

    python tests/smoke_model_binding_attach.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from valhalla_server import model_binding  # noqa: E402
from valhalla_server.evidence_completion import _local_request  # noqa: E402

OUT = ROOT / "output" / "model-binding-smoke-20261126"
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
    model_binding.unbind()
    bound = model_binding.bind(
        model="mistral-24b-valhalla-q4",
        base_url="http://127.0.0.1:18082/v1",
        protocol="openai_compatible",
    )
    report = {
        "binding": model_binding.status(),
        "interface": "valhalla_server.model_binding",
        "note": (
            "Official bind+complete against the already-available "
            "Valhalla-modified 24B. openai_compatible is a transport, not a "
            "llama.cpp product requirement. Chat completion is not native Fate "
            "forward. Default fate_verified policy was not changed."
        ),
        "steps": {},
    }
    t0 = time.time()
    healthy = model_binding.health(timeout=5)
    report["steps"]["health"] = {"ok": healthy, "seconds": round(time.time() - t0, 3)}
    if not healthy:
        report["result"] = "failed"
        report["reason"] = "bound endpoint was not healthy"
        (OUT / "smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 1

    t1 = time.time()
    try:
        result = model_binding.complete(
            [
                {"role": "system", "content": "Reply with a single word."},
                {"role": "user", "content": "Say ready."},
            ],
            temperature=0,
            max_tokens=16,
            timeout=60,
        )
        report["steps"]["interface_complete"] = {
            "ok": bool(result.text.strip()),
            "seconds": round(time.time() - t1, 3),
            "text": result.text.strip()[:200],
            "usage": result.usage,
            "model": result.model,
            "bound_model": result.binding.model,
        }
    except Exception as exc:
        report["steps"]["interface_complete"] = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
        report["result"] = "failed"
        (OUT / "smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 1

    t2 = time.time()
    try:
        # Official writer must go through the same binding, not a side client.
        if model_binding.current().model != bound.model:
            raise RuntimeError("official writer is not using the bound model")
        proposal = _local_request(
            {
                "question": "What is the codename?",
                "primary": "AUR-7",
                "candidates": [{"id": 0, "text": "Project Aurora's internal codename is AUR-7."}],
            },
            policy="smoke_binding",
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
            "used_binding": model_binding.status(),
        }
    except Exception as exc:
        report["steps"]["official_local_request"] = {
            "ok": False,
            "seconds": round(time.time() - t2, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }

    ok = report["steps"]["interface_complete"].get("ok") and report["steps"]["official_local_request"].get("ok")
    report["result"] = "passed" if ok else "failed"
    (OUT / "smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("wrote", OUT / "smoke.json")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
