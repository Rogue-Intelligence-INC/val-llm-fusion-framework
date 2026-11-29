"""Run a single longbench choice item through official ask (local bound model)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LB_DATA = ROOT / "output" / "official-industry-20261126" / "longbench-v2" / "data.json"
DEFAULT_ID = "66f2e0bc821e116aacb2bf37"


def load_item(item_id: str) -> dict:
    raw = json.loads(LB_DATA.read_text(encoding="utf-8"))
    rows = raw["data"] if isinstance(raw, dict) and "data" in raw else raw
    for row in rows:
        if row.get("_id") == item_id or row.get("id") == item_id:
            return {
                "id": row.get("_id") or row.get("id"),
                "answer": row.get("answer"),
                "question": row.get("question"),
                "choice_A": row.get("choice_A"),
                "choice_B": row.get("choice_B"),
                "choice_C": row.get("choice_C"),
                "choice_D": row.get("choice_D"),
                "context": row.get("context") or "",
                "domain": row.get("domain"),
            }
    raise SystemExit(f"item not found: {item_id}")


def main() -> int:
    item_id = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ID
    out = Path(sys.argv[2] if len(sys.argv) > 2 else f"output/one-choice-{item_id[:8]}-struct-energy").resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "VALHALLA_TEST_LIFT_INGEST_CAP": "1",
        "VALHALLA_TEST_PROMPT_TOKEN_BUDGET": "30000",
        "VALHALLA_TEST_MAX_LINES_PER_BATCH": "512",
        "VALHALLA_TEST_JOINT_SIGNAL_STRENGTHEN": "0",
        "VALHALLA_CACHE": str(out / "isolated-cache"),
        "VALHALLA_SESSION_DB": str(out / "sessions.db"),
        "VALHALLA_TENANCY_DB": str(out / "tenancy.db"),
        "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    })
    sys.path.insert(0, str(ROOT))
    from valhalla_server import evidence, internal, model_binding
    from valhalla_server.choice_signals import infer_choice_options, leading_option_from_text
    from valhalla_server.pool_nomination import module_as_integrated_energy_field

    # Prefer env/profile (VALHALLA_MODEL_PROFILE=smoke for the 0.5B speed path).
    if model_binding.resolve() is None:
        profile = os.environ.get("VALHALLA_MODEL_PROFILE", "").strip()
        if profile:
            model_binding.bind_profile(profile)
        else:
            model_binding.bind_local(model="mistral-24b-valhalla-q4", base_url="http://127.0.0.1:18082/v1")
    if not model_binding.health():
        raise RuntimeError(f"bound model unavailable: {model_binding.status()}")

    item = load_item(item_id)
    question = (
        "Answer the multiple-choice question using only the document. "
        "Reply with a single letter A, B, C, or D.\n"
        f"Question: {item['question']}\n"
        f"A. {item['choice_A']}\nB. {item['choice_B']}\n"
        f"C. {item['choice_C']}\nD. {item['choice_D']}"
    )
    workspace = evidence.workspace_key("replay", item["id"], "workspace")
    doc = evidence.parse_document({
        "title": item["id"],
        "version": "one-choice-struct-energy",
        "text": item["context"],
    })
    # Preflight: modules project onto the global winner adjudication contract.
    corpus = list(doc.get("lines") or [])
    preflight = module_as_integrated_energy_field(corpus, {2: 7.0, 24: 7.0, 25: 7.0, 26: 7.0}) or {}
    print("PREFLIGHT_WINNER", json.dumps({
        "kind": preflight.get("kind"),
        "sequence_kind": preflight.get("sequence_kind"),
        "n_groups": preflight.get("n_groups"),
        "n_winner_indexes": len(preflight.get("winner_indexes") or []),
        "winner_signal_id": (preflight.get("winner_signal_id") or "")[:24],
        "module_energy": preflight.get("module_energy"),
    }, ensure_ascii=False))

    t0 = time.perf_counter()
    evidence.activate(workspace, None, doc)
    result = evidence.ask(workspace, None, question)
    seconds = round(time.perf_counter() - t0, 3)
    answer = result.get("answer") or ""
    options = infer_choice_options(question, doc["lines"])
    # Score the option id before why-explain appendices (which can mention other letters).
    answer_core = answer.split("\n\nWhy this option", 1)[0].split("\n\nWhy this answer", 1)[0]
    thought_core = (result.get("model_thought") or "").split("\n\nWhy this option", 1)[0]
    fin_label = ((result.get("selection_finalize") or {}).get("label") if isinstance(result.get("selection_finalize"), dict) else None)
    answer_label = fin_label or leading_option_from_text(answer_core, options)
    thought_label = leading_option_from_text(thought_core, options)
    wp = (result.get("fate_coverage") or {}).get("write_pool_priority") or {}
    row = {
        "id": item["id"],
        "gold": item["answer"],
        "domain": item.get("domain"),
        "answer": answer,
        "decision": result.get("decision"),
        "reason": result.get("reason"),
        "model_thought": result.get("model_thought"),
        "answer_label": answer_label,
        "thought_label": thought_label,
        "strict_label_correct": answer_label == item["answer"],
        "adjudication_kind": wp.get("adjudication_kind"),
        "sequence_kind": wp.get("sequence_kind"),
        "anti_contamination": wp.get("anti_contamination"),
        "module_energy": wp.get("module_energy"),
        "winner_indexes": wp.get("winner_indexes"),
        "n_exclude": len(wp.get("exclude_indexes") or []),
        "pool_nomination": wp.get("pool_nomination"),
        "seconds": seconds,
    }
    (out / f"{item['id']}.json").write_text(
        json.dumps({**result, "eval": row}, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    (out / "summary.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(row, ensure_ascii=False, indent=2))
    print("REPORT", out / "summary.json")
    internal.configure_store(None)
    return 0 if row.get("strict_label_correct") else 1


if __name__ == "__main__":
    raise SystemExit(main())
