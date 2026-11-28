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

    def test_single_module_folds_set_into_one_signal(self):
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
        self.assertTrue(field.get("set_folded"))
        self.assertTrue(field.get("decisive"))
        self.assertIsNone(field.get("winner_label"))
        self.assertTrue(field.get("winner_signal_id"))
        self.assertTrue(field.get("winner_indexes"))
        by_label = {g["label"]: g for g in field.get("groups") or []}
        b_set = set(by_label["B"]["member_indexes"] or [])
        d_set = set(by_label["D"]["member_indexes"] or [])
        self.assertEqual(b_set & d_set, set())
        self.assertEqual(set(field.get("winner_indexes") or []), b_set | d_set)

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

    def test_no_unique_strength_max_folds_set_to_one_signal(self):
        """Equal top strength → fold set into one path signal (放行), not invent a letter."""
        options = {
            "options": ["B", "D"],
            "option_texts": {
                "B": "Ginsberg believes women are discriminated against by the nation and the law.",
                "D": "Ginsburg does not support providing maternity leave to women alone.",
            },
        }
        corpus = (
            ["Analysis of legal article"]
            + ["China ART body line about unmarried women."] * 10
            + ["Analysis of legal article"]
            + [
                "Equal protection and sex discrimination under national law.",
                "FMLA self-care leave was not geared to women only.",
            ] * 8
        )
        connections = {
            "B": [(22, 5.0, "signal_similarity"), (24, 4.0, "signal_similarity")],
            "D": [(23, 9.0, "signal_similarity")],
        }
        fate_scores = {"B": 99.0, "D": 1.0}
        field = selection_energy_field(
            options, corpus,
            fate_scores=fate_scores,
            connections=connections,
            line_responses={2: 10.0},
        )
        by_label = {g["label"]: g for g in field.get("groups") or []}
        self.assertEqual(
            float(by_label["B"].get("strength") or 0),
            float(by_label["D"].get("strength") or 0),
        )
        self.assertEqual(field.get("adjudication_mode"), "multi_strong_set")
        self.assertTrue(field.get("set_folded"))
        self.assertTrue(field.get("decisive"))
        self.assertIsNone(field.get("winner_label"))
        self.assertTrue(field.get("winner_signal_id"))
        self.assertEqual(set(field.get("winner_indexes") or []), {22, 23, 24})

    def test_folded_set_winner_path_releases_writer(self):
        from valhalla_server.multi_strength import integrate_official_answer

        field = {
            "n_modules": 2,
            "n_groups": 2,
            "adjudication_mode": "multi_strong_set",
            "set_folded": True,
            "winner_signal_id": "sig_folded",
            "winner_indexes": [10, 11, 20],
            "ranked_indexes": [10, 11, 20],
            "groups": [
                {"label": "B", "signal_id": "sig_b", "member_indexes": [10, 11]},
                {"label": "D", "signal_id": "sig_d", "member_indexes": [20]},
            ],
        }
        multi = {
            "field_adjudication": {
                "kind": "selection_option_field",
                "adjudication_mode": "multi_strong_set",
                "set_folded": True,
                "winner_signal_id": "sig_folded",
                "winner_indexes": [10, 11, 20],
                "n_groups": 2,
                "anti_contamination": False,
            },
            "energy_field": field,
            "indexes": [10, 11, 20],
        }
        out = integrate_official_answer(
            "Q?", ["x"] * 21, {}, {"sources": [10]},
            {"answer": "D", "model_thought": "D", "winner_fate_answer": {"status": "answered"}},
            choice_signals={"option_only": True},
            multi_strength=multi,
        )
        self.assertEqual(out.get("decision"), "answer")
        self.assertEqual(out.get("answer"), "D")

    def test_llm_probe_strong_reference_blocks_writer_flip(self):
        """LLM probe already judged → strong reference; Writer corpus flip loses."""
        from valhalla_server.multi_strength import integrate_official_answer

        options = {
            "is_choice": True,
            "scheme": "letter",
            "options": ["A", "B", "C", "D"],
            "option_texts": {
                "B": "Sex discrimination under national law.",
                "D": "Ginsburg does not support maternity leave to women alone.",
            },
        }
        multi = {
            "field_adjudication": {
                "kind": "selection_option_field",
                "adjudication_mode": "multi_strong_set",
                "set_folded": True,
                "winner_signal_id": "sig_folded",
                "winner_indexes": [0, 1],
                "n_groups": 2,
                "anti_contamination": False,
            },
            "energy_field": {
                "set_folded": True,
                "winner_signal_id": "sig_folded",
                "winner_indexes": [0, 1],
                "ranked_indexes": [0, 1],
            },
            "indexes": [0, 1],
        }
        out = integrate_official_answer(
            "Q?",
            ["b-heavy line", "d line"],
            {},
            {"sources": [0]},
            {
                "answer": "B",
                "model_thought": "B",
                "winner_fate_answer": {"status": "answered"},
            },
            choice_signals={
                "option_only": True,
                "options": options,
                "llm_strong_reference": "D",
                "llm_probe": {
                    "ok": True,
                    "leading": "D",
                    "option_scores": {"B": 0.2, "D": 0.9},
                },
            },
            multi_strength=multi,
        )
        self.assertEqual(out.get("decision"), "answer")
        self.assertEqual(out.get("fuzzy_refine"), "llm_judgment_strong_reference")
        self.assertIn("maternity", (out.get("answer") or "").casefold())
        self.assertNotEqual((out.get("answer") or "").strip(), "B")


if __name__ == "__main__":
    unittest.main()
