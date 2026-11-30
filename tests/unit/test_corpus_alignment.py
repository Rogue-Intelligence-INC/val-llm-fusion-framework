"""Fail-before / pass-after tests for original-vs-engine-scrub corpus alignment."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from valhalla_server import model_binding
from valhalla_server.corpus_alignment import (
    align_corpus,
    corpus_compatible,
    engine_strip_all_citations,
    is_false_positive_d_token,
    is_real_citation_token,
)
from valhalla_server.evidence import _incubate


def legacy_preserves(returned, original):
    return returned == original


class EngineScrubPort(unittest.TestCase):
    def test_double_space_is_collapsed(self):
        raw = "off.  By the way"
        self.assertEqual(engine_strip_all_citations(raw), "off. By the way")

    def test_ordinary_deception_word_is_a_false_positive(self):
        raw = "I'm considering getting Deception: Murder in Hong Kong or Two Rooms and a Boom."
        scrubbed = engine_strip_all_citations(raw)
        self.assertNotIn("Deception:", scrubbed)
        self.assertIn("Murder in Hong Kong", scrubbed)
        self.assertTrue(is_false_positive_d_token("Deception:"))
        self.assertFalse(is_real_citation_token("Deception:"))

    def test_real_citation_marker_is_classified(self):
        self.assertTrue(is_real_citation_token("D2:8"))
        self.assertTrue(is_real_citation_token("D12:3:4"))
        self.assertFalse(is_real_citation_token("Deception:"))
        raw = "See D2:8 for the approved latch."
        self.assertEqual(engine_strip_all_citations(raw), "See for the approved latch.")


class AlignmentAcceptsKnownScrub(unittest.TestCase):
    def test_legacy_equality_fails_and_alignment_keeps_originals(self):
        original = [
            "I'm considering getting Deception: Murder in Hong Kong or Two Rooms and a Boom.",
            "off.  By the way the wrap continues here.",
            "See D2:8 for the approved latch.",
        ]
        returned = [engine_strip_all_citations(x) for x in original]
        self.assertFalse(legacy_preserves(returned, original), "fail-before: exact equality rejects known scrub")
        aligned = corpus_compatible(returned, original)
        self.assertTrue(aligned.ok, "pass-after: known engine scrub is accepted")
        self.assertEqual(aligned.originals(), original)
        self.assertIn("Deception:", aligned.originals()[0])
        self.assertNotIn("Deception:", aligned.engine_lines()[0])
        self.assertTrue(any(c["type"] == "false_positive_d_token_stripped" for c in aligned.lines[0].changes))
        self.assertTrue(any(c["type"] == "real_citation_stripped" for c in aligned.lines[2].changes))
        self.assertIsNotNone(aligned.engine_limitation)

    def test_identical_corpus_still_accepted(self):
        lines = ["The field pairing profile for Lumen-4 is JOIN-82."]
        aligned = corpus_compatible(lines, lines)
        self.assertTrue(aligned.ok)
        self.assertEqual(aligned.reason, "identical")


class AlignmentRejectsCorruption(unittest.TestCase):
    def test_dropped_line_is_rejected(self):
        original = ["alpha line", "beta line"]
        self.assertFalse(align_corpus(original, ["alpha line"]).ok)
        self.assertEqual(align_corpus(original, ["alpha line"]).reason, "line_count_mismatch")

    def test_reordered_lines_are_rejected(self):
        original = ["alpha line", "beta line"]
        aligned = align_corpus(original, ["beta line", "alpha line"])
        self.assertFalse(aligned.ok)
        self.assertEqual(aligned.reason, "unexplained_line_mutation")

    def test_unexplained_rewrite_is_rejected(self):
        original = ["The field pairing profile for Lumen-4 is JOIN-82."]
        returned = ["The field pairing profile for Lumen-4 is secretly ZZ-00."]
        aligned = align_corpus(original, returned)
        self.assertFalse(aligned.ok)
        self.assertEqual(aligned.reason, "unexplained_line_mutation")

    def test_empty_or_non_list_is_rejected(self):
        self.assertFalse(corpus_compatible(None, ["a"]).ok)
        self.assertFalse(align_corpus(["a"], []).ok)

    def test_cross_tenant_corpora_are_not_interchangeable(self):
        tenant_a = ["Tenant A secret procedure ALPHA-1 is approved."]
        tenant_b = ["Tenant B secret procedure BETA-9 is approved."]
        # Same length, both unchanged by the known scrub, but different tenants.
        self.assertTrue(corpus_compatible(tenant_a, tenant_a).ok)
        self.assertFalse(corpus_compatible(tenant_b, tenant_a).ok)
        self.assertFalse(corpus_compatible(tenant_a, tenant_b).ok)


class IncubateUsesAlignment(unittest.TestCase):
    def setUp(self):
        model_binding.unbind()

    def tearDown(self):
        model_binding.unbind()

    def test_incubate_refuses_when_unbound(self):
        from valhalla_server.model_binding import UnboundModelError
        with self.assertRaises(UnboundModelError):
            _incubate(["a line"], {})

    def test_incubate_accepts_known_scrub_and_raises_on_corruption(self):
        model_binding.bind_local(model="mistral-24b-valhalla-q4", base_url="http://127.0.0.1:18082/v1")
        original = ["I'm considering getting Deception: Murder in Hong Kong."]
        scrubbed = [engine_strip_all_citations(original[0])]
        self.assertNotEqual(scrubbed, original)

        with patch("valhalla_server.evidence.bound_fate.incubate", return_value={"corpus": scrubbed, "snapshot": {}}):
            session, alignment = _incubate(original, {})
        self.assertEqual(session["corpus"], scrubbed)
        self.assertTrue(alignment.ok)
        self.assertEqual(alignment.originals(), original)
        self.assertNotIn("corpus_alignment", session)
        self.assertNotIn("_python_corpus_alignment", session)

        with patch("valhalla_server.evidence.bound_fate.incubate", return_value={"corpus": ["totally different text"]}):
            with self.assertRaises(RuntimeError) as ctx:
                _incubate(original, {})
        self.assertIn("not preserved", str(ctx.exception))

    def test_incubate_still_raises_when_session_is_missing(self):
        model_binding.bind_local(model="mistral-24b-valhalla-q4", base_url="http://127.0.0.1:18082/v1")
        with patch("valhalla_server.evidence.bound_fate.incubate", return_value={}):
            with self.assertRaises(RuntimeError):
                _incubate(["a"], {})


if __name__ == "__main__":
    unittest.main()
