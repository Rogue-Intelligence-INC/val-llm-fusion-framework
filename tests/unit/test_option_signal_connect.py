"""Option theses: signal similarity connect + non-flat pre-score + exclusive multi-strong."""
from __future__ import annotations

import unittest

from valhalla_server.choice_signals import (
    connect_option_to_corpus,
    fate_option_native_scores,
    option_signal_similarity,
    selection_energy_field,
)


class OptionSignalConnectTests(unittest.TestCase):
    def test_similarity_not_exact_body_only(self):
        body = "Ginsburg does not support providing maternity leave to women alone."
        line = (
            "Congress assiduously avoided a legislative package that, overall, "
            "was or would be seen as geared to women only. "
            "Justice Ginsburg recognized self-care leave in the FMLA design."
        )
        self.assertGreater(option_signal_similarity(body, line), 0.0)
        self.assertNotIn(body.casefold(), line.casefold())

    def test_connect_grounds_paraphrase_members(self):
        corpus = [
            "China ART rules discriminate against unmarried women.",
            "Ginsburg's Struck brief challenged sex discrimination by the nation and the law.",
            "Justice Ginsburg understood FMLA self-care leave as not geared to women only.",
            "Unrelated weather note.",
        ]
        d_body = "Ginsburg does not support providing maternity leave to women alone."
        rows = connect_option_to_corpus(d_body, corpus, prefer_fate=False)
        members = [index for index, _, _ in rows]
        self.assertIn(2, members)
        self.assertNotIn(3, members)

    def test_pre_score_not_flat_when_connections_differ(self):
        options = {
            "options": ["B", "D"],
            "option_texts": {
                "B": "Ginsberg believes that women are discriminated against as a result of the nation and the law.",
                "D": "Ginsburg does not support providing maternity leave to women alone.",
            },
        }
        corpus = [
            "Sex discrimination under national law was central to the Struck brief.",
            "Equal protection objected to traditional stereotypical sex roles.",
            "Congress avoided a package geared to women only; FMLA self-care leave reflects Ginsburg's view.",
            "Justice Ginsburg made sense of the self-care provisions of the FMLA.",
        ]
        scores = fate_option_native_scores(
            "What can be drawn from the documents?\nB. ...\nD. ...\n",
            options,
            corpus,
        )
        self.assertTrue(scores)
        # Either a single connected thesis wins, or strengths are differentiated.
        if len(scores) == 1:
            self.assertIn(next(iter(scores)), {"B", "D"})
            self.assertGreater(next(iter(scores.values())), 0)
        else:
            self.assertGreater(max(scores.values()), min(scores.values()))

    def test_single_module_uses_multi_strong_set_not_thesis_sort(self):
        options = {
            "options": ["B", "D"],
            "option_texts": {
                "B": "Ginsberg believes women are discriminated against by the nation and the law.",
                "D": "Ginsburg does not support providing maternity leave to women alone.",
            },
        }
        corpus = [
            "Struck equal protection themes about nation and law discrimination.",
            "FMLA self-care leave was designed so it would not be seen as geared to women only.",
            "Justice Ginsburg made sense of the FMLA self-care provisions for leave.",
        ]
        connections = {
            "B": connect_option_to_corpus(options["option_texts"]["B"], corpus, prefer_fate=False),
            "D": connect_option_to_corpus(options["option_texts"]["D"], corpus, prefer_fate=False),
        }
        fate_scores = {
            label: float(sum(score for _, score, _ in rows))
            for label, rows in connections.items()
        }
        field = selection_energy_field(
            options, corpus, fate_scores=fate_scores, connections=connections,
        )
        self.assertEqual(field.get("adjudication_mode"), "multi_strong_set")
        self.assertFalse(field.get("decisive"))
        self.assertIsNone(field.get("winner_label"))
        self.assertEqual(field.get("winner_indexes") or [], [])
        self.assertTrue(field.get("ranked_indexes"))
        by_label = {g["label"]: g for g in field.get("groups") or []}
        b_set = set(by_label["B"]["member_indexes"] or [])
        d_set = set(by_label["D"]["member_indexes"] or [])
        self.assertEqual(b_set & d_set, set())

    def test_multi_module_strength_outranks_probe_score(self):
        """Structure strength (weak-link×completeness) beats higher Fate/connect score."""
        options = {
            "options": ["A", "D"],
            "option_texts": {
                "A": "China ART rules alone show discrimination against women.",
                "D": "Ginsburg does not support providing maternity leave to women alone.",
            },
        }
        corpus = (
            ["Analysis of legal article"]
            + ["China ART Ethical Principles discriminate against unmarried women."] * 12
            + ["Analysis of legal article"]
            + [
                "Justice Ginsburg made sense of FMLA self-care leave not geared to women only.",
                "Congress avoided a package seen as maternity leave for women alone.",
            ] * 6
        )
        connections = {
            "A": connect_option_to_corpus(options["option_texts"]["A"], corpus, prefer_fate=False),
            "D": connect_option_to_corpus(options["option_texts"]["D"], corpus, prefer_fate=False),
        }
        # Deliberately give A the higher *score*; strength must still prefer D's module.
        fate_scores = {"A": 99.0, "D": 1.0}
        field = selection_energy_field(
            options, corpus,
            fate_scores=fate_scores,
            connections=connections,
            line_responses={2: 10.0, 3: 10.0},
        )
        self.assertEqual(field.get("adjudication_mode"), "weak_link_thesis")
        by_label = {g["label"]: g for g in field.get("groups") or []}
        self.assertGreater(
            float(by_label["D"].get("strength") or 0),
            float(by_label["A"].get("strength") or 0),
        )
        self.assertGreater(
            float(by_label["A"].get("pre_score") or 0),
            float(by_label["D"].get("pre_score") or 0),
        )
        self.assertEqual(field.get("winner_label"), "D")
        self.assertTrue(field.get("winner_indexes"))


    def test_disjoint_option_theses_are_not_similar_groups(self):
        from valhalla_server.sequence_signals import groups_highly_similar

        left = {
            "kind": "selection_option",
            "label": "D",
            "strength": 12.4,
            "member_indexes": [92, 88, 89, 91],
        }
        right = {
            "kind": "selection_option",
            "label": "A",
            "strength": 12.1,
            "member_indexes": [2, 24, 25, 26],
        }
        self.assertFalse(groups_highly_similar(left, right))


if __name__ == "__main__":
    unittest.main()
