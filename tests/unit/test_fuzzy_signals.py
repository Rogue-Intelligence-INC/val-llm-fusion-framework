"""Unit tests for fuzzy detection, complementarity, gravity, and the verify gate."""

from __future__ import annotations

import unittest

from valhalla_server import fuzzy_signals as fz


def _opt(label, joint, boost=None, llm=None, indexes=None):
    return {
        "id": label,
        "kind": "option",
        "option": label,
        "joint": joint,
        "boost": boost if boost is not None else joint,
        "llm": llm,
        "evidence_indexes": indexes or [],
    }


class DetectFuzzyTests(unittest.TestCase):
    def test_sharp_winner_is_not_fuzzy(self):
        field = fz.detect_fuzzy_field([_opt("A", 0.9), _opt("B", 0.15), _opt("C", 0.05)])
        self.assertFalse(field["is_fuzzy"])
        self.assertEqual(field["top_id"], "A")

    def test_close_top_signals_are_fuzzy(self):
        field = fz.detect_fuzzy_field([_opt("A", 0.55), _opt("B", 0.5), _opt("C", 0.2)], is_choice=True)
        self.assertTrue(field["is_fuzzy"])
        self.assertIn("close_top_signals", field["reasons"])
        self.assertIn("choice_field_ambiguous", field["reasons"])

    def test_thought_and_probe_disagreement_is_fuzzy(self):
        field = fz.detect_fuzzy_field(
            [_opt("A", 0.7), _opt("C", 0.65)],
            thought_leading="A",
            probe_leading="C",
            is_choice=True,
        )
        self.assertTrue(field["is_fuzzy"])
        self.assertIn("thought_probe_disagree", field["reasons"])

    def test_single_signal_is_not_fuzzy(self):
        field = fz.detect_fuzzy_field([_opt("乙", 0.99)])
        self.assertFalse(field["is_fuzzy"])


class ComplementarityAndGravityTests(unittest.TestCase):
    def test_same_option_is_complementary_competing_options_are_not(self):
        left = _opt("乙-a", 0.5, indexes=[2]); left["option"] = "乙"
        right = _opt("乙-b", 0.4, indexes=[2, 5]); right["option"] = "乙"
        same = fz.complementarity_score(left, right)
        self.assertGreaterEqual(same["score"], 0.75)
        self.assertEqual(same["relation"], "same_option")
        compete = fz.complementarity_score(_opt("甲", 0.8, indexes=[0]), _opt("乙", 0.5, indexes=[2]))
        self.assertEqual(compete["score"], 0.0)
        self.assertEqual(compete["relation"], "competing_options")

    def test_complementary_cluster_can_outweigh_an_isolated_peak(self):
        # 甲 is a single strong peak. 乙 is two complementary mid-strength signals.
        signals = [
            _opt("甲", 0.8, indexes=[0]),
            _opt("乙-a", 0.5, indexes=[2]),
            _opt("乙-b", 0.45, indexes=[3]),
        ]
        # Give the two 乙 rows the same option so they attract.
        signals[1]["option"] = "乙"
        signals[2]["option"] = "乙"
        gravity = fz.gravity_analysis(signals)
        self.assertEqual(gravity["raw_peak_option"], "甲")
        self.assertEqual(gravity["joint_option"], "乙")
        self.assertTrue(gravity["domination_averted"])
        leader = gravity["leading_basin"]
        self.assertGreater(leader["attracted_mass"], 0.8)
        self.assertIn("乙-a", leader["members"])
        self.assertIn("乙-b", leader["members"])

    def test_analyze_joint_candidate_uses_gravity_only_when_fuzzy(self):
        sharp = {
            "is_choice": True,
            "options": {"options": ["A", "B"]},
            "option_signals": {
                "options": ["A", "B"],
                "thought_leading": "A",
                "probe_leading": "A",
                "signals": {
                    "A": {"joint": 0.9, "boost": 0.9, "llm": 0.9, "evidence_indexes": [1]},
                    "B": {"joint": 0.1, "boost": 0.1, "llm": 0.1, "evidence_indexes": [2]},
                },
            },
        }
        out = fz.analyze_fuzzy_signals(choice_signals=sharp)
        self.assertFalse(out["is_fuzzy"])
        self.assertEqual(out["joint_candidate"]["option"], "A")
        self.assertFalse(out["joint_candidate"]["uses_gravity"])

        fuzzy = {
            "is_choice": True,
            "options": {"options": ["甲", "乙"]},
            "option_signals": {
                "options": ["甲", "乙"],
                "thought_leading": "甲",
                "probe_leading": "乙",
                "signals": {
                    "甲": {"joint": 0.8, "boost": 0.9, "llm": 0.2, "evidence_indexes": [0]},
                    "乙": {"joint": 0.7, "boost": 0.4, "llm": 1.0, "evidence_indexes": [2, 3]},
                },
            },
        }
        out = fz.analyze_fuzzy_signals(choice_signals=fuzzy)
        self.assertTrue(out["is_fuzzy"])
        self.assertTrue(out["joint_candidate"]["uses_gravity"])
        self.assertIn(out["joint_candidate"]["option"], {"甲", "乙"})


class OfficialGateTests(unittest.TestCase):
    def test_unverified_stays_abstain_even_with_strong_joint(self):
        fuzzy = {
            "is_fuzzy": True,
            "joint_candidate": {"option": "乙", "evidence_indexes": [0], "source": "llm_and_boost", "uses_gravity": True},
        }
        decision, reason, answer = fz.fuzzy_emit_reason(
            fuzzy,
            {"decision": "abstain", "reason": "one_or_more_facets_unverified"},
            {"decision": "answer", "answer": "乙"},
        )
        self.assertEqual(decision, "abstain")
        self.assertEqual(reason, "one_or_more_facets_unverified")
        self.assertIsNone(answer)

    def test_verified_compatible_joint_may_emit(self):
        fuzzy = {
            "is_fuzzy": True,
            "joint_candidate": {"option": "乙", "evidence_indexes": [0], "source": "llm_and_boost", "uses_gravity": True},
        }
        decision, reason, answer = fz.fuzzy_emit_reason(
            fuzzy,
            {"decision": "answer", "reason": "all_facets_fate_verified", "sources": [0]},
            {"decision": "answer", "answer": "乙、69001"},
        )
        self.assertEqual(decision, "answer")
        self.assertEqual(reason, "fuzzy_joint_verified")
        self.assertEqual(answer, "乙")

    def test_verified_conflicting_joint_abstains(self):
        fuzzy = {
            "is_fuzzy": True,
            "joint_candidate": {"option": "乙", "evidence_indexes": [2], "source": "llm_and_boost", "uses_gravity": True},
        }
        decision, reason, answer = fz.fuzzy_emit_reason(
            fuzzy,
            {"decision": "answer", "reason": "all_facets_fate_verified", "sources": [0]},
            {"decision": "answer", "answer": "甲"},
        )
        self.assertEqual(decision, "abstain")
        self.assertEqual(reason, "fuzzy_joint_conflicts_verified")
        self.assertIsNone(answer)



class DecideOfficialOutputFuzzyTests(unittest.TestCase):
    def _fuzzy(self, option="乙"):
        return {
            "is_fuzzy": True,
            "field": {"is_fuzzy": True, "reasons": ["close_top_signals"]},
            "signals": [{"id": "甲", "mass": 0.8, "option": "甲"}, {"id": "乙", "mass": 0.7, "option": "乙"}],
            "complementarity": [],
            "gravity": {"raw_peak_option": "甲", "joint_option": option, "domination_averted": True, "basins": [], "pairs": [], "attraction": {}},
            "joint_candidate": {"option": option, "evidence_indexes": [0], "source": "llm_and_boost", "uses_gravity": True},
            "complement_indexes": [0],
        }

    def test_decide_integrates_thought_via_multi_strength_not_fuzzy_alone(self):
        from valhalla_server.fate_coverage import decide_official_output
        # A determinate thought is integrated by Fate; fuzzy is channel-only.
        out = decide_official_output(
            "根据文档，选甲或乙。",
            ["徽章 69007 属于乙组。"],
            {"decision": "abstain", "reason": "one_or_more_facets_unverified"},
            {},
            {"decision": "answer", "answer": "乙", "sources": [0], "model_thought": "乙"},
            require_complete_verification=True,
            fuzzy_analysis=self._fuzzy(),
        )
        self.assertEqual(out["decision"], "answer")
        self.assertEqual(out["reason"], "fate_integrated_answer")
        self.assertEqual(out["answer"], "乙")
        self.assertTrue(out["fuzzy_signals"]["is_fuzzy"])
        self.assertEqual(out["fuzzy_signals"]["joint_candidate"]["option"], "乙")
        self.assertIn("multi_strength", out)

    def test_decide_abstains_without_determinate_integrated_answer(self):
        from valhalla_server.fate_coverage import decide_official_output
        out = decide_official_output(
            "根据文档，选甲或乙。",
            ["徽章 69007 属于乙组。"],
            {"decision": "abstain", "reason": "one_or_more_facets_unverified"},
            {},
            {"decision": "abstain", "answer": "", "sources": [], "model_thought": ""},
            require_complete_verification=True,
            fuzzy_analysis=self._fuzzy(),
        )
        self.assertEqual(out["decision"], "abstain")
        self.assertEqual(out["reason"], "fate_integrated_abstain")
        self.assertEqual(out["answer"], "")


if __name__ == "__main__":
    unittest.main()
