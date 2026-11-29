import unittest

from valhalla_server.fate_bundle import parse_facets, resolve_bundle


SOURCES = {0: "sig-alpha", 1: "sig-beta", 2: "sig-alpha"}


def response(index, scores=(3., 1., 3.), decision="emit"):
    return {"fog_decision": {"decision": decision}, "retrieval_corpus_idx": index,
            "fate_grasp": {"candidate_indices": [0, 1, 2], "candidate_scores": scores,
                           "alg_delta_rel": .05}}


class FateBundleTests(unittest.TestCase):
    def test_facts_have_distinct_question_responses(self):
        result = resolve_bundle([response(0), response(1, (1., 3., 1.))], SOURCES)
        self.assertEqual(result["decision"], "answer")
        left, right = result["facets"]
        self.assertEqual(left["source_signal_id"], "sig-alpha")
        self.assertEqual(right["source_signal_id"], "sig-beta")
        self.assertEqual(left["bundle_signal_responses"], {"sig-alpha": 1., "sig-beta": 1. / 3})
        self.assertEqual(right["bundle_signal_responses"], {"sig-alpha": 1. / 3, "sig-beta": 1.})

    def test_same_signal_cannot_count_as_two_facts(self):
        result = resolve_bundle([response(0), response(2)], SOURCES)
        self.assertEqual(result["reason"], "facets_converged_on_same_source_signal")
        self.assertEqual(result["decision"], "abstain")

    def test_collision_on_selected_signal_withholds_only_that_facet(self):
        result = resolve_bundle([response(0), response(1, (1., 3., 1.))], SOURCES,
                                ambiguous_signals={"sig-alpha"})
        self.assertEqual(result["decision"], "abstain")
        self.assertEqual(result["facets"][0]["reason"], "source_signal_collision")
        self.assertEqual(result["facets"][1]["decision"], "answer")

    def test_withheld_or_ambiguous_native_readout_abstains(self):
        for row in (response(1, decision="abstain"), response(1, (1., 1., 1.)), response(False)):
            with self.subTest(row=row):
                self.assertEqual(resolve_bundle([response(0), row], SOURCES)["decision"], "abstain")

    def test_parse_distinct_bounded_stimuli(self):
        self.assertEqual(parse_facets(None, "question"), ("question",))
        self.assertEqual(parse_facets([" A ", "B"], "question"), ("A", "B"))
        for value in ([], ["A", " A "], "A", ["x" * 2001], [str(i) for i in range(5)]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_facets(value, "question")
