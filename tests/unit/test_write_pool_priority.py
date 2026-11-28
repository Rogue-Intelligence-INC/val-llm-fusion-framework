import unittest

from valhalla_server.evidence_completion import prioritize_write_pool, _canonical_prompt


class WritePoolPriorityTests(unittest.TestCase):
    def test_winner_signal_stays_first_and_losers_excluded(self):
        pool = [
            {"id": 2, "text": "Answer leak", "score": 10.0, "method": "direct_fate_response"},
            {"id": 1, "text": "light list", "score": 0.0, "method": "sequence_id_signal"},
            {"id": 4, "text": "heavy list", "score": 0.0, "method": "sequence_id_signal"},
            {"id": 9, "text": "other", "score": 1.0, "method": "primary"},
        ]
        ordered = prioritize_write_pool(
            pool,
            winner_indexes=[4],
            exclude_indexes=[1, 2],
            winner_signal_id="sig_group_winner",
        )
        self.assertEqual([item["id"] for item in ordered], [4, 9])
        self.assertEqual(ordered[0]["method"], "winner_signal")
        self.assertEqual(ordered[0]["signal_id"], "sig_group_winner")

    def test_preserve_order_keeps_winner_before_alphabet(self):
        # "zebra" would sort after "apple" alphabetically; priority must win.
        candidates = [
            {"id": 4, "text": "zebra winner", "method": "winner_signal"},
            {"id": 9, "text": "apple supplement", "method": "primary"},
        ]
        record, mapping = _canonical_prompt("q", {"answer": ""}, candidates, preserve_order=True)
        self.assertEqual(record["candidates"][0]["text"], "zebra winner")
        self.assertEqual(mapping[0], 4)
        record2, mapping2 = _canonical_prompt("q", {"answer": ""}, candidates, preserve_order=False)
        self.assertEqual(record2["candidates"][0]["text"], "apple supplement")
        self.assertEqual(mapping2[0], 9)


if __name__ == "__main__":
    unittest.main()
