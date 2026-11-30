"""In-process check that the official hookup reaches the local 24B.

Does not start serve(), does not talk to the isolated gateway, and does not
load a built-in vault model. Output goes to output/hookup-verify-20261126/.
"""

from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from valhalla_server import evidence_completion, model_binding
from valhalla_server.model_binding import bind_local, unbind

OUT = ROOT / "output" / "hookup-verify-20261126"
LOCAL_MODEL = "mistral-24b-valhalla-q4"
LOCAL_BASE_URL = "http://127.0.0.1:18082/v1"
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


def _source_ok() -> dict:
    src = inspect.getsource(evidence_completion._local_request)
    imports = inspect.getsource(evidence_completion)
    return {
        "uses_model_binding": "bound_complete" in src and "bound_model" in src,
        "imports_model_binding": "valhalla_server.model_binding" in imports,
        "imports_mistral_head": "from valhalla_server.mistral_head" in imports or "import mistral_head" in imports,
        "mentions_18080_literal": "18080" in src,
        "writer_source_excerpt": src.strip()[:800],
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    unbind()
    bound = bind_local(model=LOCAL_MODEL, base_url=LOCAL_BASE_URL, protocol="openai_compatible")
    info = model_binding.status()
    report = {
        "interface": "valhalla_server.model_binding.bind_local",
        "binding": info,
        "source_checks": _source_ok(),
        "wrong_port_18080": "18080" in (info or {}).get("base_url", ""),
        "correct_port_18082": (info or {}).get("base_url", "").startswith("http://127.0.0.1:18082/"),
        "correct_model": (info or {}).get("model") == LOCAL_MODEL,
        "steps": {},
        "stages": {
            "uses_bound_local_24b": [
                "model_binding.complete",
                "evidence_completion._local_request / local_answer / local_judge",
            ],
            "still_not_24b_native_fate": [
                "evidence incubate / _infer_question / Fate probes (ValhallaBase, decode=native)",
                "baked valhalla-fused-v1 / unified-core-v1 if an engine is started later",
            ],
        },
        "note": (
            "Local 24B attachment via the official binding interface. "
            "Not a built-in vault model. Chat completion is not native Fate forward. "
            "Default require_complete_verification was not changed."
        ),
    }
    t0 = time.time()
    ok_health = model_binding.health(timeout=5)
    report["steps"]["health"] = {"ok": ok_health, "seconds": round(time.time() - t0, 3)}
    if not ok_health:
        report["result"] = "failed"
        report["reason"] = "bound local endpoint was not healthy"
        (OUT / "hookup.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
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
            "model": result.model,
            "bound_model": result.binding.model,
            "bound_base_url": result.binding.base_url,
            "usage": result.usage,
        }
    except Exception as exc:
        report["steps"]["interface_complete"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        report["result"] = "failed"
        (OUT / "hookup.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 1

    t2 = time.time()
    try:
        live = model_binding.current()
        if live.model != bound.model or "18082" not in live.base_url:
            raise RuntimeError(f"official writer would not hit local 24B: {live}")
        proposal = evidence_completion._local_request(
            {
                "question": "What is the codename?",
                "primary": "AUR-7",
                "candidates": [{"id": 0, "text": "Project Aurora's internal codename is AUR-7."}],
            },
            policy="hookup_verify",
            system=(
                "Return JSON only. Use decision=complete, cite source 0, and "
                "set answer to the codename from the evidence."
            ),
            schema=TINY_SCHEMA,
            max_tokens=80,
        )
        report["steps"]["official_local_request"] = {
            "ok": isinstance(proposal, dict) and proposal.get("answer") in {"AUR-7", "AUR-7."},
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

    src = report["source_checks"]
    hookup_ok = (
        ok_health
        and report["steps"]["interface_complete"].get("ok")
        and report["steps"]["official_local_request"].get("ok")
        and report["correct_port_18082"]
        and report["correct_model"]
        and not report["wrong_port_18080"]
        and src["uses_model_binding"]
        and src["imports_model_binding"]
        and not src["imports_mistral_head"]
        and not src["mentions_18080_literal"]
    )
    report["result"] = "passed" if hookup_ok else "failed"
    (OUT / "hookup.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("wrote", OUT / "hookup.json")
    return 0 if hookup_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
