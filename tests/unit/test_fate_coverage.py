import unittest
from unittest.mock import patch

from valhalla_server.fate_coverage import verify


def native(scores):
    return {"fog_decision": {"decision": "emit"}, "fate_grasp": {
        "candidate_indices": list(range(len(scores))), "candidate_scores": scores, "alg_delta_rel": .1}}


class FateCoverageTests(unittest.TestCase):
    def check(self, supplement_score):
        question = "Which procedure covers calibration?"
        corpus = ["The equipment reference lists a storage plan.", "The field procedure covers calibration."]
        candidates = [{"id": 0, "text": corpus[0], "score": 2.0, "method": "primary"},
                      {"id": 1, "text": corpus[1], "score": supplement_score,
                       "method": "coupled_container_cross_check"}]
        # Reverse: leader line loses; calibration line wins bidirectional.
        readings = {corpus[0]: native([1.0, 1.1]), corpus[1]: native([1.5, 1.1])}
        with patch("valhalla_server.fate_coverage.candidate_pool", return_value=candidates):
            return verify(question, [question], corpus, lambda _: (native([2.0, supplement_score]), {}),
                          lambda _: readings.__getitem__)

    def test_field_supplement_binds_after_leader_fails_reverse(self):
        result = self.check(1.95)
        self.assertEqual(result["decision"], "answer")
        self.assertEqual(result["reason"], "all_facets_fate_verified")
        self.assertEqual(result["sources"], [1])
        self.assertEqual(result["facets"][0]["reason"], "bidirectional_fate_support")
        self.assertEqual(result["facets"][0]["decision"], "answer")
        self.assertEqual(result["facets"][0]["source_index"], 1)
        self.assertTrue(result["facets"][0]["checks"])
        self.assertEqual(result["facets"][0]["field_supplements"], [1])

    def test_weaker_field_source_stays_out_of_field_supplements(self):
        result = self.check(1.7)
        # Leader fails reverse; weaker coupled line never enters the field queue.
        self.assertEqual(result["facets"][0]["field_supplements"], [])
        self.assertEqual(result["facets"][0]["decision"], "abstain")
        self.assertEqual(result["facets"][0]["reason"], "facet_signal_not_distinct")
        self.assertEqual(result["decision"], "abstain")
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
