import math
import unittest
from tests.unit import _helpers
from valhalla_server.fate_signal_gate import FEATURES, features, resolve_fitted


class SignalGateTests(unittest.TestCase):
    def setUp(self):
        self.row = {'fog_decision': {'decision': 'abstain'}, 'fate_grasp': {
            'candidate_indices': [0, 1], 'candidate_scores': [2, 1]}}
        self.corpus = ['Project Aurora codename is AUR-7 as of 2026.',
                       'Project Aurora battery supplier is Helix Cells.']
        self.model = {'feature_indices': list(range(7)), 'weights': [0]*7,
                      'bias': 0, 'threshold': .5}

    def test_finite_fate_only_features(self):
        cs = features(self.row, self.corpus, 'What is Project Aurroa codename?')
        self.assertTrue(all(len(c['signals']) == len(FEATURES) and
                            all(math.isfinite(v) for v in c['signals']) for c in cs))
        # Fate algebra only: strength + margin; lexical slots stay zero.
        self.assertGreater(cs[0]['signals'][0], cs[1]['signals'][0])
        self.assertTrue(all(c['signals'][i] == 0.0 for c in cs for i in range(2, 7)))

    def test_threshold_and_original_decision(self):
        r = resolve_fitted(self.row, self.corpus, 'Aurora?', self.model)
        self.assertEqual(r['answer'], self.corpus[0])
        self.assertEqual(r['source_index'], 0)
        self.assertEqual(r['original_engine_decision'], 'abstain')
        self.assertFalse(r['score_is_calibrated_probability'])
        self.model['threshold'] = .51
        self.assertEqual(resolve_fitted(self.row, self.corpus, 'Aurora?', self.model)['status'], 'abstain')

    def test_empty_pool_never_answers(self):
        self.assertEqual(resolve_fitted({}, self.corpus, 'Aurora?', self.model)['status'], 'abstain')

    def test_only_nominated_sources_and_no_gold_use(self):
        self.row['fate_grasp'] = {'candidate_indices': [1], 'candidate_scores': [2]}
        a = resolve_fitted(self.row, self.corpus, 'Aurora?', self.model)
        self.row['gold'] = {'answer': self.corpus[0]}
        self.assertEqual(a, resolve_fitted(self.row, self.corpus, 'Aurora?', self.model))
        self.assertEqual(a['source_index'], 1)

    def test_invalid_models_rejected_even_with_empty_pool(self):
        for change in [{'weights': []}, {'feature_indices': [7], 'weights': [1]},
                       {'bias': float('nan')}, {'threshold': 2}, {'weights': [float('inf')]*7}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                resolve_fitted({}, [], '', dict(self.model, **change))


if __name__ == '__main__':
    unittest.main()
