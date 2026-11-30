"""Evaluation integrity tests: no models, no services, no historical writes."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation_core import RunStore, atomic_json, grade, is_abstention
from validation_cases import generate
import strict_grade
import reproduce_all


def example(**gold):
    return {"facts": [{"id": "s1", "text": "Project Alpha's codename is VX-123456."}],
            "gold": {"type": "span", "values": ["VX-123456"], "support_ids": ["s1"], **gold}}


class GraderIntegrityTests(unittest.TestCase):
    def test_abstention_is_entire_answer_in_both_languages(self):
        for s in ["I don't know.", "根据已摄入的资料无法确定。", "Insufficient evidence."]:
            self.assertTrue(is_abstention(s))
        for s in ["I don't know, but 900 meters.", "资料不足，无法确定。但翼展是九百米。", "No, VX-123456.", ""]:
            self.assertFalse(is_abstention(s))

    def test_gold_keyword_in_wrong_claim_never_passes(self):
        for a in ["NOT VX-123456, the answer is VY-999999.", "VX-123456 is not Alpha's code.",
                  "I don't know, but VX-123456.", "VX-123456 and VY-999999."]:
            self.assertIsNot(grade(example(), a)["pass"], True)

    def test_value_and_supporting_statement_pass(self):
        for a in ["VX-123456", "Project Alpha's codename is VX-123456."]:
            self.assertTrue(grade(example(), a)["pass"])

    def test_multihop_intermediate_evidence_is_not_the_answer(self):
        c={'facts':[{'id':'s1','text':'Project Alpha buys batteries from Beta Cells.'},
                    {'id':'s2','text':'Beta Cells is owned by ORG-123456.'}],
           'gold':{'type':'span','values':['ORG-123456'],'support_ids':['s1','s2']}}
        self.assertIsNot(grade(c,'Project Alpha buys batteries from Beta Cells.')["pass"],True)
        self.assertTrue(grade(c,'Beta Cells is owned by ORG-123456.')["pass"])

    def test_verbatim_clause_with_value_is_valid_not_a_keyword_pass(self):
        c={'facts':[{'id':'s1','text':"Project Alpha's current code is VX-123456; it is not VY-999999."}],
           'gold':{'type':'span','values':['VX-123456'],'support_ids':['s1']}}
        self.assertTrue(grade(c,"[corpus:0] [fate:2@0] Project Alpha's current code is VX-123456")["pass"])
        self.assertIsNot(grade(c,"Project Beta's current code is VX-123456")["pass"],True)
        self.assertFalse(grade(c,'Project Alpha')["pass"])

    def test_unknown_set_member_and_duplicates_fail(self):
        c = example(type="set", values=["Aurora", "Borealis"], support_ids=[])
        self.assertTrue(grade(c, "Aurora, Borealis")["pass"])
        for a in ["Aurora, Borealis, Andromeda", "Aurora, Aurora, Borealis", "Aurora"]:
            self.assertFalse(grade(c, a)["pass"])

    def test_abstention_cannot_hide_an_answer(self):
        c = example(type="abstain", values=[], support_ids=[])
        self.assertTrue(grade(c, "I don't know.")["pass"])
        self.assertFalse(grade(c, "资料不足，无法确定。但翼展是九百米。")["pass"])

    def test_conflict_is_scored(self):
        c = example(type="conflict", values=["VX-123456", "VY-999999"], support_ids=[])
        self.assertTrue(grade(c, "VX-123456, VY-999999")["pass"])
        self.assertTrue(grade(c, "I don't know")["pass"])
        self.assertFalse(grade(c, "VX-123456")["pass"])

    def test_incomplete_text_is_review_not_pass(self):
        g = grade(example(), "VX-123456", complete=False)
        self.assertIsNone(g["pass"])
        self.assertTrue(g["review"])

    def test_citations_are_checked_when_supplied(self):
        self.assertFalse(grade(example(), '{"answer":"VX-123456","evidence_ids":["foreign"]}')["pass"])
        self.assertFalse(grade(example(), '{"answer":"VX-123456","extra":"unverified claim"}')["pass"])
        self.assertTrue(grade(example(), '{"answer":"VX-123456","evidence_ids":["s1"]}')["pass"])

    def test_noncanonical_answer_is_review_never_keyword_pass(self):
        self.assertIsNone(grade(example(), "I think the answer is VX-123456, with an extra claim.")["pass"])

    def test_strict_legacy_counterexamples_and_unknown_support(self):
        strict_grade.self_check()
        self.assertIsNone(strict_grade.lexical_support("Anything", ""))
        self.assertFalse(strict_grade.grade("swap2", "No.")["pass"])


class StoreIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "run"
        self.identity = {"build": "a", "data": "b"}
    def tearDown(self):
        self.tmp.cleanup()
    def store(self, resume=False, identity=None):
        return RunStore(self.root, identity or self.identity, ["one", "two"], resume=resume)
    def result(self, pass_value=True):
        return {"suite": "x", "arm": "fate", "protocol": "M", "outcome": "ANSWER", "seconds": .1,
                "grade": {"pass": pass_value, "review": pass_value is None, "abstained": False}}

    def test_interrupt_resume_keeps_completed_and_errors(self):
        s = self.store()
        with s.acquire():
            s.record("one", error="timeout")
            s.record("one", self.result())
            self.assertEqual(s.summarize(interrupted=True)["status"], "INTERRUPTED")
        r = self.store(resume=True)
        with r.acquire():
            attempts, done = r.rows()
            self.assertEqual(len(attempts), 2)
            self.assertEqual(set(done), {"one"})
            r.record("two", self.result(False))
            final = r.summarize()
            self.assertEqual(final["status"], "COMPLETE")
            self.assertEqual(final["error_attempts"], 1)
            self.assertEqual(final["metrics"]["x/fate/M"]["auto_correct"], 1)

    def test_changed_identity_refuses_resume(self):
        self.store()
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            self.store(resume=True, identity={"build": "changed"})

    def test_unknown_id_and_duplicate_complete_refused(self):
        s = self.store()
        with self.assertRaisesRegex(ValueError, "Unknown"):
            s.record("stale", self.result())
        s.record("one", self.result())
        with self.assertRaisesRegex(ValueError, "overwrite"):
            s.record("one", self.result())

    def test_foreign_files_do_not_fill_missing_items(self):
        s = self.store()
        atomic_json(self.root / "old_results.json", {"pass": True})
        s.record("one", self.result())
        summary = s.summarize()
        self.assertEqual(summary["status"], "INCOMPLETE")
        self.assertIsNone(summary["overall_score"])
        self.assertEqual(summary["pending"], ["two"])

    def test_tampered_artifact_is_invalid(self):
        s = self.store()
        s.record("one", self.result())
        s._path("one").write_text('{}', encoding="utf-8")
        s.record("two", self.result())
        with self.assertRaisesRegex(ValueError, "tampered"):
            s.summarize()

    def test_compact_cache_does_not_retain_full_engine_state(self):
        s=self.store()
        s.record('one',{**self.result(),'trace':{'large_state':['x']*1000}})
        self.assertNotIn('trace',s._record_cache[1]['one']['result'])
        self.assertIn('trace',json.loads(s._path('one').read_text())['result'])

    def test_uncommitted_artifact_is_retained(self):
        s=self.store()
        atomic_json(s._path('one'), {'uncommitted':'evidence'})
        s.record('one',self.result())
        files=list((s.root/'orphan-artifacts').glob('*.json'))
        self.assertEqual(len(files),1)
        self.assertEqual(json.loads(files[0].read_text())['uncommitted'],'evidence')

    def test_truncated_tail_preserved_and_resume_possible(self):
        s = self.store()
        s.record("one", self.result())
        with s.journal.open("ab") as f:
            f.write(b'{"incomplete":')
        r = self.store(resume=True)
        r.record("two", self.result())
        self.assertEqual(r.summarize()["status"], "COMPLETE")
        self.assertTrue((self.root / "interrupted-tails.jsonl").exists())

    def test_live_lock_prevents_second_writer(self):
        s = self.store()
        with s.acquire():
            with self.assertRaisesRegex(RuntimeError, "locked"):
                with self.store(resume=True).acquire():
                    self.fail("should not enter")

    def test_review_kept_in_denominator_and_not_supported_is_not_pass(self):
        s = self.store()
        s.record("one", self.result(None))
        s.record("two", {"suite":"x","arm":"fate","protocol":"M","outcome":"NOT_SUPPORTED"})
        metric = s.summarize()["metrics"]["x/fate/M"]
        self.assertEqual(metric["auto_correct"], 0)
        self.assertEqual(metric["accuracy_bounds"], [0, 1])
        self.assertEqual(metric["task_success_bounds"], [0, .5])
        self.assertEqual(metric["not_supported"], 1)


class DatasetTests(unittest.TestCase):
    def test_default_size_and_unique_identity(self):
        data = generate()
        self.assertEqual(len(data), 420)
        self.assertEqual(len({c['id'] for c in data}), 420)
        for c in data:
            self.assertTrue(set(c['gold']['support_ids']).issubset({f['id'] for f in c['facts']}))
            self.assertEqual(len({f['id'] for f in c['facts']}), len(c['facts']))
    def test_seed_reproducible_but_distinct(self):
        self.assertEqual(generate(11, 10, 6), generate(11, 10, 6))
        self.assertNotEqual(generate(11, 10, 6), generate(12, 10, 6))


class LegacyCollectorTests(unittest.TestCase):
    def test_failed_step_and_stale_files_never_pass(self):
        with mock.patch.object(reproduce_all, 'load', side_effect=AssertionError('must not read shared files')):
            verdicts = reproduce_all.collect(False, [{'name':'extreme_targeted','exit':1}])
        self.assertTrue(verdicts)
        self.assertTrue(all(v['verdict'] == 'FAIL' for v in verdicts))
    def test_zero_exits_without_run_identity_still_invalid(self):
        steps = [{'name':n,'exit':0} for n in ['probe_fate_gateway','probe_corpus_switch','smoke','extreme_targeted']]
        self.assertEqual(reproduce_all.collect(True, steps)[0]['verdict'], 'FAIL')


if __name__ == "__main__":
    unittest.main()
