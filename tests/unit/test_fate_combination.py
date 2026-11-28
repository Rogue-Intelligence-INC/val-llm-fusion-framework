import copy
import unittest

from tests.unit.test_fate_field_grasp import sample
from valhalla_server.fate_combination import isolated_source_signal, resolve_combination


class CombinationTests(unittest.TestCase):
    def test_source_identity_comes_from_native_patch(self):
        fragment = {"id": "seg_0", "line_start": 0, "line_end": 0, "patch_vector": [0.42, -0.7]}
        first = isolated_source_signal({"fragments": [fragment]})
        self.assertEqual(first, isolated_source_signal({"snapshot": {"fragments": [dict(fragment, id="other")]}}))
        self.assertNotEqual(first, isolated_source_signal({"fragments": [dict(fragment, patch_vector=[0.43, -0.7])]}))

    def test_combines_distinct_fields_and_exposes_signed_force(self):
        row, corpus, session = sample()
        full = resolve_combination(row, corpus, session)
        fields = resolve_combination(row, corpus, session, edges=False)
        top = full["candidates"][0]
        self.assertGreaterEqual(len(top["signals"][0]["signal_ids"]), 2)
        self.assertGreater(top["signals"][0]["positive_interactions"], 0)
        self.assertNotEqual(top["combined_score"], fields["candidates"][0]["combined_score"])

    def test_abstains_when_native_candidates_tie_inside_same_carrier(self):
        row, corpus, session = sample()
        session["fragments"] = [dict(session["fragments"][0], line_end=1)]
        row["fate_grasp"].update(candidate_scores=[1., 1.], selected_fragments=["seg_0"], fragment_scores=[1.])
        result = resolve_combination(row, corpus, session)
        self.assertEqual(result["relative_margin"], 0.)
        self.assertIsNone(result["source_index"])

    def test_legacy_names_are_transport_only(self):
        row, corpus, session = sample()
        before = resolve_combination(row, corpus, session)
        updated = copy.deepcopy(session)
        renamed = copy.deepcopy(row)
        renamed["fate_grasp"]["selected_fragments"] = ["new0", "new1"]
        for i, fragment in enumerate(updated["fragments"]):
            fragment["id"] = f"new{i}"
        updated["fragments"].reverse()
        self.assertEqual(before, resolve_combination(renamed, corpus, updated))
