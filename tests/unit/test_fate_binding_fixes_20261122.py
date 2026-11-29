"""Fail-before / pass-after tests for binding, nearby swaps, probe traces, and usage.

These use mocks only. They do not call the engine or the 24B. They are not an
independent generalization proof for the 42-item eval set.
"""
from __future__ import annotations

import json
import unittest
from http.client import HTTPException
from unittest.mock import patch

from valhalla_server.evidence_completion import _remap_sources
from valhalla_server.fate_coverage import (
    historical_nearby_ratio,
    numeric_terms_compatible,
    verify,
    _nearby_references,
    _reference_context,
)
from valhalla_server.fate_step_correction import release_corrected


def native(scores, floor=0.1):
    return {"fog_decision": {"decision": "emit"}, "fate_grasp": {
        "candidate_indices": list(range(len(scores))),
        "candidate_scores": scores,
        "alg_delta_rel": floor,
    }}


class NearbyNumericSwap(unittest.TestCase):
    def test_historical_ratio_treats_22_and_2023_as_a_match(self):
        self.assertGreaterEqual(historical_nearby_ratio("22", "2023"), 2 / 3)

    def test_new_rule_rejects_year_vs_day_false_positive(self):
        self.assertFalse(numeric_terms_compatible("22", "2023"))
        question = "How many bass before the 7/22 trip?"
        # Line mentions a year and a count, but not 22.
        text = "On 2023/08/11 I caught 7 largemouth bass."
        self.assertEqual(_nearby_references(question, text), [])

    def test_fuzzy_nearby_swaps_retired_for_exact_signal_ids(self):
        self.assertFalse(numeric_terms_compatible("CAL-72", "CAL-70"))
        self.assertFalse(numeric_terms_compatible("72", "70"))
        question = "What is the CAL-72 setting?"
        text = "The nearby record lists CAL-70 only."
        self.assertEqual(_nearby_references(question, text), [])


class SharedPreambleNotCompetitor(unittest.TestCase):
    def test_multi_facet_preamble_is_not_used_as_shared_context(self):
        facets = (
            "For a wall installation of Lumen-4, what mount do I need",
            "For a wall installation of Lumen-4, which pairing profile do I use in the field",
        )
        ctx = _reference_context(facets)
        self.assertTrue(ctx)
        self.assertNotIn("do I", ctx)
        self.assertIn("Lumen-4", ctx)

    def test_preamble_outscoring_a_distinct_facet_no_longer_rejects_when_siblings_exist(self):
        """Fail-before: shared preamble scored higher than the mount facet.

        Pass-after: with siblings as the only reverse corpus, the mount line
        beats the pairing question and is accepted.
        """
        question = "For a wall installation of Lumen-4, what mount do I need and which pairing profile do I use?"
        facets = [
            "For a wall installation of Lumen-4, what mount do I need",
            "For a wall installation of Lumen-4, which pairing profile do I use in the field",
        ]
        corpus = [
            "The field pairing profile for Lumen-4 is JOIN-82.",
            "For a wall installation, use mounting bracket MNT-47 on Lumen-4.",
        ]

        def probe(text):
            if "mount" in text and "pairing" not in text:
                return native([0.5, 2.0]), {}
            if "pairing" in text:
                return native([2.0, 0.5]), {}
            return native([1.0, 1.0]), {}

        def prepare(references):
            def read(candidate_text):
                scores = []
                for ref in references:
                    if "mounting bracket" in candidate_text:
                        if "what mount" in ref:
                            scores.append(1.20)
                        elif "pairing profile" in ref:
                            scores.append(1.05)
                        else:
                            # preamble / control — historically the max competitor
                            scores.append(1.26)
                    else:
                        scores.append(1.0 if "pairing" in ref else 0.8)
                return native(scores, floor=0.05)
            return read

        pool_mount = [
            {"id": 1, "text": corpus[1], "score": 2.0, "method": "primary"},
        ]
        pool_pair = [
            {"id": 0, "text": corpus[0], "score": 2.0, "method": "primary"},
        ]

        def pool(*_args, **_kwargs):
            responses = _args[3] if len(_args) > 3 else {}
            leader = max(responses, key=responses.get)
            return pool_mount if leader == 1 else pool_pair

        with patch("valhalla_server.fate_coverage.candidate_pool", side_effect=pool):
            result = verify(question, facets, corpus, probe, prepare)
        self.assertEqual(result["decision"], "answer", result)
        self.assertEqual(set(result["sources"]), {0, 1})
        mount = result["facets"][0]
        self.assertEqual(mount["decision"], "answer")
        self.assertEqual(mount["source_index"], 1)
        self.assertEqual(mount["reason"], "bidirectional_fate_support")
        self.assertTrue(mount["checks"])


class DirectCandidateAfterLeaderFails(unittest.TestCase):
    def test_historical_field_only_loop_would_skip_a_ranked_direct_source(self):
        # Document the old filter: only coupled supplements were tried after top.
        top = {"id": 0, "text": "unrelated tree stand", "score": 2.0, "method": "primary"}
        other = {"id": 1, "text": "I caught 7 largemouth bass", "score": 1.6, "method": "direct_fate_response"}
        floor = 0.1
        field = [c for c in [other] if c["method"] == "coupled_container_cross_check"
                 and 0 <= floor < 1 and c["score"] >= top["score"] * (1. - floor)]
        self.assertEqual(field, [])

    def test_second_direct_source_is_bound_after_leader_fails_reverse(self):
        question = "How many Instagram followers do I currently have?"
        corpus = [
            "I will use Instagram polls with my followers.",
            "I'm now at 600 followers, which is a nice milestone!",
        ]

        def probe(_text):
            return native([2.0, 1.7]), {}

        def prepare(references):
            def read(candidate_text):
                if "600 followers" in candidate_text:
                    return native([1.5, 1.1], floor=0.05)
                return native([1.0, 1.2], floor=0.05)
            return read

        pool = [
            {"id": 0, "text": corpus[0], "score": 2.0, "method": "primary"},
            {"id": 1, "text": corpus[1], "score": 1.7, "method": "direct_fate_response"},
        ]
        with patch("valhalla_server.fate_coverage.candidate_pool", return_value=pool):
            result = verify(question, [question], corpus, probe, prepare)
        self.assertEqual(result["decision"], "answer")
        self.assertIn(1, result["sources"])
        self.assertEqual(result["facets"][0]["source_index"], 1)
        self.assertEqual(result["facets"][0]["reason"], "bidirectional_fate_support")
        self.assertTrue(result["facets"][0]["checks"])
        self.assertEqual(result["reason"], "all_facets_fate_verified")


class ProbeErrorKeepsLaterFacets(unittest.TestCase):
    def test_historical_abort_dropped_the_remaining_facet(self):
        recorded = []

        def historical(facets, probe):
            trace = {"facets": []}
            try:
                for facet in facets:
                    trace["facets"].append({"question": facet, "decision": "answer"})
                    probe(facet)
            except OSError:
                return {**trace, "reason": "native_probe_unavailable"}
            return trace

        def probe(text):
            recorded.append(text)
            if "power" in text:
                raise OSError("Native probe changed the active evidence")
            return None

        facets = ["Tell me the calibration code", "Tell me its maximum transmit power"]
        # First succeeds and is recorded, second raises: historical returns with 1 facet.
        # Simulate append-before-probe vs after: match production (probe then append).
        def historical_prod(facets, probe):
            trace = {"facets": []}
            try:
                for facet in facets:
                    probe(facet)
                    trace["facets"].append({"question": facet, "decision": "answer"})
            except OSError:
                return {**trace, "reason": "native_probe_unavailable"}
            return trace

        dropped = historical_prod(facets, probe)
        self.assertEqual(dropped["reason"], "native_probe_unavailable")
        self.assertEqual(len(dropped["facets"]), 1)

    def test_verify_records_the_failed_facet_and_keeps_going(self):
        question = "Tell me both the calibration code and its maximum transmit power."
        facets = [
            "Tell me the Cove repeater field calibration code",
            "Tell me its maximum transmit power",
        ]
        corpus = ["Cove repeater field calibration uses CAL-72.", "Unrelated note."]
        seen = []

        def probe(text):
            seen.append(text)
            # Only the second facet probe fails; the parent question probe succeeds.
            if text == facets[1]:
                raise OSError("Native probe changed the active evidence")
            return native([2.0, 0.4]), {}

        def prepare(references):
            def read(_text):
                n = max(2, len(references))
                scores = [1.5] + [1.0] * (n - 1)
                return native(scores, floor=0.05)
            return read

        pool = [{"id": 0, "text": corpus[0], "score": 2.0, "method": "primary"}]
        with patch("valhalla_server.fate_coverage.candidate_pool", return_value=pool):
            result = verify(question, facets, corpus, probe, prepare)
        self.assertEqual(result["decision"], "abstain")
        self.assertEqual(len(result["facets"]), 2, result["facets"])
        self.assertEqual(result["facets"][0]["decision"], "answer")
        self.assertEqual(result["facets"][1]["reason"], "native_probe_unavailable")
        self.assertIn("power", result["facets"][1]["question"])
        self.assertTrue(any("power" in item for item in seen))
        self.assertEqual(result["reason"], "one_or_more_facets_unverified")


class UsagePassthrough(unittest.TestCase):
    def test_release_keeps_local_completion_usage(self):
        corpus = ["The field procedure covers calibration."]
        trace = {
            "decision": "answer",
            "reason": "all_facets_fate_verified",
            "question": "Which procedure covers calibration?",
            "facets": [{"decision": "answer", "source_index": 0}],
        }

        def proposal(_q, _p, _ev):
            return {
                "decision": "complete",
                "answer": "The field procedure covers calibration.",
                "sources": [0],
                "usage": {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52},
            }

        release = release_corrected(trace, corpus, proposal)
        self.assertEqual(release["decision"], "answer")
        self.assertEqual(release["usage"]["completion_tokens"], 12)
        thought = next(step for step in release["steps"] if step["action"] == "model_thought")
        self.assertEqual(thought["usage"]["completion_tokens"], 12)

    def test_remap_does_not_drop_usage(self):
        proposal = {"decision": "complete", "sources": [0], "answer": "ok",
                    "usage": {"completion_tokens": 3}}
        out = _remap_sources(proposal, {0: 4})
        self.assertEqual(out["sources"], [4])
        self.assertEqual(out["usage"]["completion_tokens"], 3)


class SiblingStillBlocksCrossBinding(unittest.TestCase):
    def test_a_line_that_prefers_the_other_facet_is_still_rejected(self):
        facets = [
            "For Dock Gate DG-3, give the approved latch module",
            "For Dock Gate DG-3, give the maintenance bypass profile",
        ]
        corpus = [
            "Inspection record for Dock Gate DG-3. The approved latch module is LCH-31.",
            "For Dock Gate DG-3 maintenance bypass, use profile BYP-16.",
        ]

        def probe(text):
            # Both facets wrongly lead with the latch line first.
            return native([2.0, 0.5]), {}

        def prepare(references):
            def read(candidate_text):
                scores = []
                for ref in references:
                    if "latch" in ref:
                        scores.append(1.4)
                    else:
                        scores.append(1.1)
                return native(scores, floor=0.05)
            return read

        pool = [{"id": 0, "text": corpus[0], "score": 2.0, "method": "primary"}]
        with patch("valhalla_server.fate_coverage.candidate_pool", return_value=pool):
            result = verify("report both", facets, corpus, probe, prepare)
        # The latch line may authorize the latch facet, but the bypass facet
        # must not accept a line that reverse-prefers "latch".
        bypass = result["facets"][1]
        self.assertEqual(result["facets"][0]["decision"], "answer")
        self.assertEqual(bypass["decision"], "abstain")
        self.assertEqual(bypass["reason"], "facet_signal_not_distinct")
        self.assertEqual(result["decision"], "abstain")
        self.assertEqual(result["reason"], "one_or_more_facets_unverified")


if __name__ == "__main__":
    unittest.main()
