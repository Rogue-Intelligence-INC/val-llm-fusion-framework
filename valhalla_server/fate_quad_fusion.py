"""Experimental Fate egress through one container coupling and a second native pass."""

from itertools import combinations
import math
import re

from valhalla_server.fate_combination import fragments
from valhalla_server.fate_field import finite, fragment_signal_id, observe


POLICY = "quad_fusion"
COUPLING_FLOOR = 0.20
MAX_CONTAINERS = 4
LINES_PER_CONTAINER = 3
TAG = re.compile(r"\[(?:corpus|fate):[^\]]*\]\s*")


def _cosine(a, b):
    return max(-1., min(1., math.fsum(x * y for x, y in zip(a, b))))


def coupling(left, right):
    """One continuous score; distance attenuates proximity, never interference."""
    coherence = _cosine(left["patch"], right["patch"])
    distance = math.dist(left["center"], right["center"])
    scale = 1.0 + (left["spread"] + right["spread"]) / 2
    proximity = math.exp(-distance / scale) * max(0., coherence)
    a, b = (x["amplitude"] * x["activation"] for x in (left, right))
    balance = 2 * a * b / (a * a + b * b) if a or b else 0.
    interference = balance * coherence
    complement = math.sqrt(max(0., 1. - coherence * coherence))
    joint = 1. - (1. - proximity) * (1. - abs(interference))
    score = math.sqrt(left["activation"] * right["activation"]) * joint * (.75 + .25 * complement)
    return {"distance": distance, "field_coherence": coherence, "proximity": proximity,
            "signed_interference": interference, "complementarity": complement, "coupling": score}


def _geometry(nodes):
    weights = [node["field_strength"] ** 2 for node in nodes]
    energy = math.fsum(weights)
    positions = [node["position"] for node in nodes]
    center = [math.fsum(w * x for w, x in zip(weights, axis)) / energy for axis in zip(*positions)]
    spread = math.sqrt(math.fsum(w * math.dist(center, p) ** 2 for w, p in zip(weights, positions)) / energy)
    return center, spread, math.sqrt(energy / len(nodes))


def _containers(row, session, corpus):
    grasp = row.get("fate_grasp") or {}
    responses = {index: score for index, score in zip(grasp.get("candidate_indices") or [],
                                                      grasp.get("candidate_scores") or [])
                 if type(index) is int and 0 <= index < len(corpus) and finite(score) and score > 0}
    raw = {(fragment_signal_id(f), f.get("line_start"), f.get("line_end")): f for f in fragments(session)}
    observed = observe(row, session)["fragments"]
    ceiling = max((f["native_activation"] for f in observed), default=0.)
    containers = {}
    for f in observed:
        if not f.get("nodes") or f["native_activation"] <= 0:
            continue
        tag, start, end = f["signal_id"], f["line_start"], f["line_end"]
        patch = raw.get((tag, start, end), {}).get("patch_vector") or []
        if not patch or not all(map(finite, patch)) or not all(type(x) is int for x in (start, end)):
            continue
        candidates = [i for i in responses if start <= i <= end]
        candidates.sort(key=lambda i: (-responses[i], corpus[i]))
        if not candidates or not (norm := math.hypot(*patch)):
            continue
        center, spread, amplitude = _geometry(f["nodes"])
        container = {"signal_id": tag, "patch": [x / norm for x in patch], "center": center,
                     "spread": spread, "amplitude": amplitude, "activation": f["native_activation"] / ceiling,
                     "source_indices": candidates[:LINES_PER_CONTAINER], "native_range": (start, end)}
        # A repeated exact pattern carries one vote; its label is only used by observe().
        old = containers.get(tag)
        if old is None or container["activation"] > old["activation"]:
            containers[tag] = container
    return sorted(containers.values(), key=lambda c: (-c["activation"], c["signal_id"]))[:8]


def select_group(row, session, corpus):
    containers = _containers(row, session, corpus)
    pair_map = {}
    for a, b in combinations(containers, 2):
        if len(a["patch"]) != len(b["patch"]) or len(a["center"]) != len(b["center"]):
            continue
        if set(a["source_indices"]) & set(b["source_indices"]):
            continue
        key = tuple(sorted((a["signal_id"], b["signal_id"])))
        pair_map[key] = coupling(a, b)
    best, best_score = (), 0.
    for size in range(2, min(MAX_CONTAINERS, len(containers)) + 1):
        for group in combinations(sorted(c["signal_id"] for c in containers), size):
            values = [pair_map.get(pair, {}).get("coupling", 0.) for pair in combinations(group, 2)]
            if min(values) < COUPLING_FLOOR:
                continue
            score = math.fsum(values) / len(values) * (1. + .25 * (size - 2))
            if score > best_score:
                best, best_score = group, score
    return {"policy": POLICY, "coupling_floor": COUPLING_FLOOR, "group_score": best_score,
            "geometry": "exported_native_fragment_state",
            "containers": [{k: v for k, v in c.items() if k != "patch"} for c in containers],
            "pairs": [{"signals": list(key), **value} for key, value in sorted(pair_map.items())],
            "selected_signals": list(best)}


def _native_answer(response):
    row = (response.get("rows") or [{}])[0]
    text = TAG.sub("", str(row.get("answer") or "")).strip()
    decision = (row.get("fog_decision") or {}).get("decision")
    return {"answer": text, "native_decision": decision, "decode_path": row.get("decode_path"),
            "quad_routing_reported": "fate_ingress_quad_cycle" in (response.get("features") or [])}


def _normalized(text):
    return " ".join(text.lower().split()).rstrip(".!?。！？")


def _source_span(text, lines):
    if text.isascii():
        pattern = re.compile(rf"(?<!\w){re.escape(text)}(?!\w)")
        return any(pattern.search(_normalized(line)) for line in lines)
    return any(text in _normalized(line) for line in lines)


def fuse(row, session, corpus, pulse):
    trace = select_group(row, session, corpus)
    group = [item for item in trace["containers"] if item["signal_id"] in trace["selected_signals"]]
    if not group:
        return {**trace, "reason": "no_coupled_container_group"}
    # Recover source text only after selection; keep each container's originals for ablation.
    group.sort(key=lambda c: c["signal_id"])
    # Cache each subset within the request. Once a container is removed,
    # assess the necessity of every container in the resulting smaller group.
    readings = {}

    def read(items):
        key = tuple(item["signal_id"] for item in items)
        offsets = list(dict.fromkeys(i for item in items for i in item["source_indices"]))
        if key not in readings:
            readings[key] = _native_answer(pulse([corpus[i] for i in offsets]))
        return offsets, readings[key]

    offsets, with_group = read(group)
    trace.update(second_pass=with_group, source_indices=offsets)
    full = _normalized(with_group["answer"])
    if not with_group["quad_routing_reported"] or with_group["native_decision"] != "emit" or not full:
        return {**trace, "reason": "quad_pass_withheld"}
    if _source_span(full, [corpus[i] for i in offsets]):
        return {**trace, "reason": "quad_pass_returned_single_source_span"}
    removals = []
    while len(group) >= 2:
        for container in group:
            remaining = [item for item in group if item is not container]
            _, omitted = read(remaining)
            if not omitted["quad_routing_reported"]:
                return {**trace, "ablation": removals, "reason": "quad_ablation_has_no_native_trace"}
            same = omitted["native_decision"] == "emit" and _normalized(omitted["answer"]) == full
            removals.append({"removed_signal_id": container["signal_id"],
                             "remaining_signals": [item["signal_id"] for item in remaining],
                             "same_answer": same, **omitted})
            if same:
                group = remaining
                break
        else:
            break
    trace["ablation"] = removals
    if len(group) < 2:
        return {**trace, "reason": "quad_answer_not_dependent_on_all_containers"}
    offsets, with_group = read(group)
    trace.update(source_indices=offsets, final_signals=[item["signal_id"] for item in group], final_pass=with_group)
    return {**trace, "reason": "quad_answer_changed_under_each_container_removal", "answer": with_group["answer"]}
