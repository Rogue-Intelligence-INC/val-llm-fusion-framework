import unittest
from tests.unit import _helpers
from tests.fate_grasp_varied_cases import generate,KINDS
from tests.validation_core import grade


class VariedCasesTests(unittest.TestCase):
    def test_balanced_deterministic_unique_and_fresh(self):
        cases=generate()
        self.assertEqual(cases,generate());self.assertNotEqual(cases,generate(seed=123))
        self.assertEqual(len(cases),120);self.assertEqual(len({c['id'] for c in cases}),120)
        self.assertEqual(len({c['question'] for c in cases}),120)
        self.assertEqual({k:sum(c['kind']==k for c in cases) for k in KINDS},{k:10 for k in KINDS})
        self.assertEqual(sum(c['language']=='zh' for c in cases),24)

    def test_gold_has_valid_support_and_canonical_values_grade_correct(self):
        for c in generate():
            with self.subTest(case=c['id']):
                ids={f['id'] for f in c['facts']}
                self.assertEqual(len(ids),len(c['facts']))
                self.assertTrue(set(c['gold']['support_ids'])<=ids)
                value="I don't know." if c['gold']['type']=='abstain' else ', '.join(c['gold']['values'])
                self.assertTrue(grade(c,value)['pass'])

    def test_missing_requires_abstention_and_multihop_requires_final_value(self):
        for c in generate(count=12):
            if c['kind']=='absent':self.assertFalse(grade(c,c['facts'][0]['text'])['pass'])
            if c['kind']=='multihop':
                supplier=next(f['text'] for f in c['facts'] if f['id']==c['gold']['support_ids'][0])
                self.assertFalse(grade(c,supplier)['pass'])

    def test_rejects_partial_category_count(self):
        with self.assertRaises(ValueError):generate(count=13)


if __name__=='__main__':unittest.main()
