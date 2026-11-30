import unittest
from unittest.mock import patch

from valhalla_server import model_binding
from valhalla_server.evidence import (
    _ask_fate_verified, apply_dual_strength_reinforcement, organize_official_evidence)
from valhalla_server.fate_coverage import divergent_dual_strength_indexes, high_similarity_near_name
from valhalla_server.fate_step_correction import release_corrected


CORPUS = [
    "The equipment reference lists a storage plan.",
    "The field procedure covers calibration.",
]


def trace(second="answer"):
    facets = [
        {"question": "Which procedure covers calibration?", "decision": "answer",
         "reason": "bidirectional_fate_support", "source_index": 1},
        {"question": "What does the equipment reference list?", "decision": second,
         "reason": "bidirectional_fate_support" if second == "answer" else "facet_signal_not_distinct",
         "source_index": 0 if second == "answer" else None},
    ]
    return {"policy": "fate_verified", "decision": "abstain" if second != "answer" else "answer",
            "reason": "one_or_more_facets_unverified" if second != "answer" else "all_facets_fate_verified",
            "question": "Report both facts.", "facets": facets, "sources": [1] if second != "answer" else [1, 0]}


class StepCorrectionTests(unittest.TestCase):
    def setUp(self):
        model_binding.bind_local(model="mistral-24b-valhalla-q4", base_url="http://127.0.0.1:18082/v1")
        # v4: verify no longer calls run_choice_probe; LLM process is signal-only.
        process = patch(
            "valhalla_server.evidence.process_question_with_llm",
            return_value={"ok": False},
        )
        process.start()
        self.addCleanup(process.stop)

    def tearDown(self):
        model_binding.unbind()

    def proposal(self, question, _primary, _sources, **_kwargs):
        if question.startswith("Correct this step"):
            return {"decision": "complete", "answer": "The equipment reference lists a storage plan.", "sources": [0]}
        return {"decision": "complete", "answer": (
            "The field procedure covers calibration. "
            "The equipment reference lists annual storage plan ZX-9."), "sources": [1, 0]}

    def test_valhalla_corrects_around_the_model_thought(self):
        release = release_corrected(trace(), CORPUS, self.proposal)
        self.assertEqual(release["decision"], "answer")
        self.assertEqual(release["reason"], "joint_answer")
        self.assertEqual([step["action"] for step in release["steps"]],
                         ["valhalla_correct", "model_thought", "valhalla_correct"])
        self.assertEqual(release["steps"][1]["answer"],
                         "The field procedure covers calibration. "
                         "The equipment reference lists annual storage plan ZX-9.")
        self.assertEqual(release["answer"],
                         "The field procedure covers calibration. The equipment reference lists storage plan.")
        self.assertNotIn("ZX-9", release["answer"])
        self.assertEqual(release["sources"], [1, 0])

    def test_unverified_facet_still_asks_the_model_legacy(self):
        """Historical simulation: a partial facet still produced a joint answer."""
        release = release_corrected(
            trace("abstain"), CORPUS, self.proposal,
            require_complete_verification=False, legacy_full_fallback=True,
        )
        self.assertEqual(release["decision"], "answer")
        self.assertEqual(release["sources"], [1])
        self.assertEqual(release["answer"], "The field procedure covers calibration.")
        self.assertNotIn("ZX-9", release["answer"])

    def test_unverified_facet_now_abstains(self):
        release = release_corrected(trace("abstain"), CORPUS, self.proposal)
        self.assertEqual(release["decision"], "abstain")
        self.assertEqual(release["reason"], "one_or_more_facets_unverified")
        self.assertEqual(release["answer"], "")
        self.assertEqual(release["sources"], [])
        self.assertTrue(release["steps"][0]["authorized_only"])
        self.assertEqual([step["action"] for step in release["steps"]],
                         ["valhalla_correct", "model_thought"])
        self.assertTrue(release["steps"][1]["answer"])

    def test_no_fate_response_still_asks_the_model_legacy(self):
        """Historical simulation: missing Fate still fell through to the model."""
        blocked = {"decision": "abstain", "question": "Report both facts.", "facets": [
            {"decision": "abstain", "reason": "no_fate_response"}]}
        release = release_corrected(
            blocked, CORPUS, self.proposal,
            require_complete_verification=False, legacy_full_fallback=True,
        )
        self.assertEqual(release["decision"], "answer")
        self.assertEqual(release["reason"], "joint_answer")

    def test_no_fate_response_now_abstains(self):
        blocked = {"decision": "abstain", "question": "Report both facts.", "facets": [
            {"decision": "abstain", "reason": "no_fate_response"}]}
        release = release_corrected(blocked, CORPUS, self.proposal)
        self.assertEqual(release["decision"], "abstain")
        self.assertIn(release["reason"], {"no_fate_response", "one_or_more_facets_unverified"})
        self.assertEqual(release["answer"], "")

    def test_model_abstain_does_not_invent_a_source_line(self):
        def declined(_question, _primary, _sources, **_kwargs):
            return {"decision": "abstain", "answer": "", "sources": []}

        release = release_corrected(trace(), CORPUS, declined)
        self.assertEqual(release["decision"], "abstain")
        self.assertEqual(release["answer"], "")
        self.assertEqual(release["reason"], "model_abstained")

    def test_evidence_release_integrates_thought_when_facet_unverified(self):
        """Multi-strength Fate integration may release a determinate thought; reverse alone does not gate."""
        document = {"title": "Procedure", "version": "v1", "effective_date": "",
                    "revision_id": "rev", "lines": CORPUS}
        result = {"decision": "abstain", "answer": "withheld", "citation": None}
        thought = self.proposal("Report both facts.", None, [1, 0])["answer"]

        def fake_process(_question, _corpus, _responses, **_kwargs):
            return {"ok": True, "answer_draft": thought, "leading": None,
                    "phase": "test_process"}

        with patch("valhalla_server.evidence.verify", return_value=trace("abstain")), \
             patch("valhalla_server.evidence.local_answer", self.proposal), \
             patch("valhalla_server.evidence.process_question_with_llm", side_effect=fake_process):
            released = _ask_fate_verified(result, None, {"engine": {}, "document": document}, CORPUS,
                                          {}, "Report both facts.", ("a", "b"), False, None,
                                          require_complete_verification=False)
        self.assertEqual(released["decision"], "answer")
        self.assertEqual(released["reason"], "fate_integrated_answer")
        thought = released.get("model_thought") or ""
        self.assertIn("calibration", thought)
        self.assertIn("calibration", released.get("answer") or "")
        self.assertEqual(released["fate_coverage"]["reason"], "one_or_more_facets_unverified")
        self.assertEqual(released["fate_coverage"]["fate_final"]["authority"], "fate")
        self.assertEqual(released["fate_coverage"]["fate_final"]["decision"], "answer")

    def test_evidence_release_integrates_when_a_facet_is_unverified(self):
        document = {"title": "Procedure", "version": "v1", "effective_date": "",
                    "revision_id": "rev", "lines": CORPUS}
        result = {"decision": "abstain", "answer": "withheld", "citation": None}
        thought = self.proposal("Report both facts.", None, [1, 0])["answer"]

        def fake_process(_question, _corpus, _responses, **_kwargs):
            return {"ok": True, "answer_draft": thought, "leading": None,
                    "phase": "test_process"}

        with patch("valhalla_server.evidence.verify", return_value=trace("abstain")), \
             patch("valhalla_server.evidence.local_answer", self.proposal), \
             patch("valhalla_server.evidence.process_question_with_llm", side_effect=fake_process):
            released = _ask_fate_verified(result, None, {"engine": {}, "document": document}, CORPUS,
                                          {}, "Report both facts.", ("a", "b"), False, None)
        self.assertEqual(released["decision"], "answer")
        self.assertEqual(released["reason"], "fate_integrated_answer")
        self.assertTrue(released.get("citation") or released.get("citations"))
        self.assertIn("step_correction", released)
        actions = [step["action"] for step in released["step_correction"]["steps"]]
        self.assertIn("llm_process_signal", actions)
        self.assertTrue(released.get("model_thought") or released["step_correction"]["steps"][0].get("answer"))
        final = released["fate_coverage"]["fate_final"]
        self.assertEqual(final["authority"], "fate")
        self.assertEqual(final["decision"], "answer")

    def test_conflict_pool_asks_model_but_withholds_unverified(self):
        calls = {"n": 0}

        def proposal(question, _primary, evidence):
            calls["n"] += 1
            calls["ids"] = [item["id"] for item in evidence]
            return {"decision": "complete", "answer": "RC-832", "sources": [1]}

        blocked = {
            "policy": "fate_verified",
            "decision": "abstain",
            "reason": "one_or_more_facets_unverified",
            "question": "Which recovery plan currently governs Aster Gate-87?",
            "facets": [{"decision": "abstain", "reason": "forward_signal_tie"}],
            "sources": [],
        }
        corpus = ["Aster Gate-87 previously used RC-190.", "Aster Gate-87 currently uses RC-832."]
        organized = [{"id": 0, "text": corpus[0]}, {"id": 1, "text": corpus[1]}]
        release = release_corrected(blocked, corpus, proposal, organized=organized)
        self.assertEqual(calls["n"], 1)
        self.assertEqual(calls["ids"], [0, 1])
        self.assertEqual(release["decision"], "abstain")
        self.assertEqual(release["reason"], "one_or_more_facets_unverified")
        self.assertEqual(release["answer"], "")
        self.assertEqual(release["sources"], [])
        self.assertEqual(release["steps"][1]["answer"], "RC-832")

    def test_over_similar_near_name_is_not_emitted_but_model_still_thinks(self):
        question = "Which coolant is approved for Keel Unit-34?"
        corpus = [
            "Keel Unit-34 is mounted on rack 8; its coolant approval is not documented.",
            "Keel Unit-34X is approved for coolant CL-765.",
        ]
        self.assertFalse(high_similarity_near_name(question, corpus[0]))
        self.assertTrue(high_similarity_near_name(question, corpus[1]))
        payload = {
            "policy": "fate_verified",
            "decision": "answer",
            "reason": "all_facets_fate_verified",
            "question": question,
            "facets": [{"question": question, "decision": "answer",
                        "reason": "bidirectional_fate_support", "source_index": 1}],
            "sources": [1],
        }

        def proposal(_question, _primary, _evidence):
            return {"decision": "complete", "answer": "The approved coolant is CL-765.", "sources": [1]}

        release = release_corrected(payload, corpus, proposal)
        self.assertEqual(release["decision"], "abstain")
        self.assertEqual(release["reason"], "high_similarity_near_name")
        self.assertEqual(release["answer"], "")
        self.assertEqual(release["sources"], [])
        self.assertEqual([step["action"] for step in release["steps"]],
                         ["valhalla_correct", "model_thought", "valhalla_correct"])
        self.assertIn("CL-765", release["steps"][1]["answer"])

    def test_exact_entity_source_is_still_emitted(self):
        question = "Which coolant is approved for Keel Unit-34?"
        corpus = ["Keel Unit-34 is approved for coolant CL-100."]
        payload = {
            "policy": "fate_verified",
            "decision": "answer",
            "reason": "all_facets_fate_verified",
            "question": question,
            "facets": [{"question": question, "decision": "answer",
                        "reason": "bidirectional_fate_support", "source_index": 0}],
            "sources": [0],
        }

        def proposal(_question, _primary, _evidence):
            return {"decision": "complete", "answer": "The approved coolant is CL-100.", "sources": [0]}

        release = release_corrected(payload, corpus, proposal)
        self.assertEqual(release["decision"], "answer")
        self.assertEqual(release["reason"], "joint_answer")
        self.assertIn("CL-100", release["answer"])

    def test_official_organize_includes_fuzzy_complements(self):
        corpus = ["Primary fact.", "Unranked line.", "Complementary fact."]
        row = {
            "fog_decision": {"decision": "emit", "reason": "bound_model_ready"},
            "fate_grasp": {"candidate_indices": [0], "candidate_scores": [2.0]},
            "retrieval_corpus_idx": 0,
        }
        trace_payload = {"decision": "answer", "facets": [
            {"decision": "answer", "source_index": 0},
        ]}
        with patch("valhalla_server.evidence.complete", return_value={
            "decision": "abstain", "reason": "insufficient_or_conflicting_evidence",
            "sources": [], "judge_called": True, "judge_attempts": 1,
        }) as selector:
            organized, completion = organize_official_evidence(
                trace_payload, row, {}, corpus, "Report both facts.",
                include_indexes=[(2, "fuzzy_complement_signal")])
        selector.assert_called_once()
        self.assertEqual(completion["status"], "called")
        self.assertTrue(any(item.get("id") == 0 for item in organized))
        self.assertTrue(any(item.get("id") == 2 and item.get("method") == "fuzzy_complement_signal"
                            for item in organized))

    def test_unverified_over_similar_thought_is_still_not_emitted(self):
        question = "Which coolant is approved for Keel Unit-34?"
        corpus = ["Keel Unit-34X is approved for coolant CL-765."]
        payload = {
            "decision": "abstain",
            "reason": "one_or_more_facets_unverified",
            "question": question,
            "facets": [{"decision": "abstain", "reason": "facet_signal_not_distinct"}],
            "sources": [],
        }

        def proposal(_question, _primary, _evidence):
            return {"decision": "complete", "answer": "CL-765", "sources": [0]}

        release = release_corrected(payload, corpus, proposal, organized=[{"id": 0, "text": corpus[0]}])
        self.assertEqual(release["decision"], "abstain")
        self.assertEqual(release["reason"], "one_or_more_facets_unverified")
        self.assertEqual(release["sources"], [])
        self.assertEqual(release["steps"][1]["action"], "model_thought")
        self.assertEqual(release["steps"][1]["answer"], "CL-765")

    def _official_ask(self, question, corpus, verify_trace, thought, completion=None):
        document = {"title": "Register", "version": "v1", "effective_date": "",
                    "revision_id": "rev", "lines": corpus}
        result = {"decision": "abstain", "answer": "withheld", "citation": None}
        completion = completion or {
            "decision": "abstain", "reason": "insufficient_or_conflicting_evidence",
            "sources": [], "judge_called": True, "judge_attempts": 1,
        }

        def fake_organize(_trace, _row, _session, corpus_, _question, include_indexes=None, **_kwargs):
            organized = [{"id": index, "text": corpus_[index]} for index in range(len(corpus_))]
            return organized, {"status": "called", **completion}

        def fake_answer(_question, _primary, _evidence, **_kwargs):
            return {"decision": "complete", "answer": thought, "sources": verify_trace.get("sources") or []}

        def fake_process(_question, _corpus, _responses, **_kwargs):
            # v4: LLM process emits a signal; Writer/local_answer is not an emitter.
            return {"ok": True, "answer_draft": thought, "leading": None,
                    "phase": "test_process"}

        with patch("valhalla_server.evidence.verify", return_value=dict(verify_trace)), \
             patch("valhalla_server.evidence.organize_official_evidence", side_effect=fake_organize), \
             patch("valhalla_server.evidence.local_answer", side_effect=fake_answer), \
             patch("valhalla_server.evidence.process_question_with_llm", side_effect=fake_process):
            return _ask_fate_verified(
                result, None, {"engine": {}, "document": document}, corpus,
                {}, question, (question,), False, None,
            )

    def test_fate_final_sees_all_official_channels(self):
        question = "Which retention policy is current for Wren Schema-51?"
        corpus = [
            "source_id=s-old | authority=operations-register | effective_date=2026-11-18 | Wren Schema-51: authorized value = RT-327.",
            "source_id=s-new | authority=operations-register | effective_date=2026-11-22 | supersedes=s-old | Wren Schema-51: authorized value = RT-723. This record explicitly supersedes s-old for the same attribute.",
        ]
        verify_trace = {
            "policy": "fate_verified", "decision": "answer",
            "reason": "all_facets_fate_verified", "question": question,
            "facets": [{"question": question, "decision": "answer",
                        "reason": "bidirectional_fate_support", "source_index": 1,
                        "checks": [{"reason": "bidirectional_fate_support",
                                    "reverse_strength": 10.0, "reverse_competitor": 5.0}]}],
            "sources": [1],
        }
        released = self._official_ask(
            question, corpus, verify_trace, "The current retention policy is RT-723.",
            completion={"decision": "answer", "reason": "selected_complete_source_evidence",
                        "sources": [1], "judge_called": True, "judge_attempts": 1},
        )
        final = released["fate_coverage"]["fate_final"]
        self.assertEqual(final["authority"], "fate")
        channels = final["channels"]
        self.assertEqual(channels["verify_reason"], "all_facets_fate_verified")
        self.assertEqual(channels["evidence_completion"]["reason"], "selected_complete_source_evidence")
        self.assertTrue(channels["model_thought"])
        self.assertIn(1, channels["dual_strength_indexes"])
        self.assertFalse(channels["dual_strength_unresolved"])
        self.assertEqual(released["decision"], "answer")
        self.assertEqual(released["reason"], "fate_integrated_answer")
        self.assertIn("RT-723", released["answer"])
        actions = [step["action"] for step in released["step_correction"]["steps"]]
        self.assertIn("llm_process_signal", actions)

    def test_fate_final_integrates_multi_strength_instead_of_dual_withhold(self):
        """Equal-date divergent records: multi-strength compares; no forward_signal_tie gate."""
        question = "Who is the current controller for Finch Ledger-13?"
        corpus = [
            "source_id=s-a | authority=operations-register | effective_date=2026-11-20 | Finch Ledger-13: authorized value = Tala Noor.",
            "source_id=s-b | authority=operations-register | effective_date=2026-11-20 | Finch Ledger-13: authorized value = Enzo Vale.",
        ]
        verify_trace = {
            "policy": "fate_verified", "decision": "answer",
            "reason": "all_facets_fate_verified", "question": question,
            "facets": [{"question": question, "decision": "answer",
                        "reason": "bidirectional_fate_support", "source_index": 1}],
            "sources": [1],
        }
        released = self._official_ask(question, corpus, verify_trace, "Enzo Vale")
        self.assertEqual(released["decision"], "answer")
        self.assertEqual(released["reason"], "fate_integrated_answer")
        self.assertIn("Enzo Vale", released["answer"])
        final = released["fate_coverage"]["fate_final"]
        self.assertEqual(final["authority"], "fate")
        self.assertFalse(final["channels"]["dual_strength_unresolved"])
        self.assertTrue(final["channels"]["multi_strength_unresolved"])
        self.assertGreaterEqual(final["channels"]["multi_strength"]["n_strong"], 2)
        self.assertTrue(final["channels"]["model_thought"])

    def test_fate_final_keeps_exact_entity_when_judge_abstains(self):
        question = "What is the standby schedule for Ilex Station-56?"
        corpus = [
            "source_id=s-near | authority=operations-register | effective_date=2026-11-20 | Ilex Station-65 uses schedule ST-642.",
            "source_id=s-exact | authority=operations-register | effective_date=2026-11-20 | Ilex Station-56 uses schedule ST-246.",
        ]
        verify_trace = {
            "policy": "fate_verified", "decision": "answer",
            "reason": "all_facets_fate_verified", "question": question,
            "facets": [{"question": question, "decision": "answer",
                        "reason": "bidirectional_fate_support", "source_index": 1}],
            "sources": [1],
        }
        released = self._official_ask(
            question, corpus, verify_trace, "Ilex Station-56 uses schedule ST-246.",
        )
        self.assertEqual(released["decision"], "answer")
        self.assertEqual(released["reason"], "fate_integrated_answer")
        self.assertIn("ST-246", released["answer"])
        final = released["fate_coverage"]["fate_final"]
        self.assertEqual(final["authority"], "fate")
        self.assertFalse(final["channels"]["dual_strength_unresolved"])
        self.assertTrue(final["channels"]["model_thought"])

    def test_fate_final_does_not_emit_over_similar_near_name(self):
        question = "Which coolant is approved for Keel Unit-34?"
        corpus = [
            "source_id=s-exact | Keel Unit-34 is mounted on rack 8; its coolant approval is not documented.",
            "source_id=s-near | Keel Unit-34X is approved for coolant CL-765.",
        ]
        verify_trace = {
            "policy": "fate_verified", "decision": "answer",
            "reason": "all_facets_fate_verified", "question": question,
            "facets": [{"question": question, "decision": "answer",
                        "reason": "bidirectional_fate_support", "source_index": 1}],
            "sources": [1],
        }
        released = self._official_ask(question, corpus, verify_trace, "The approved coolant is CL-765.")
        self.assertEqual(released["decision"], "abstain")
        self.assertEqual(released["reason"], "high_similarity_near_name")
        self.assertEqual(released["step_correction"]["sources"], [])
        final = released["fate_coverage"]["fate_final"]
        self.assertEqual(final["authority"], "fate")
        self.assertEqual(final["channels"]["high_similarity_sources"], [1])
        self.assertTrue(final["channels"]["model_thought"])
        self.assertIn("CL-765", released["model_thought"])

    def test_fate_final_integrates_unverified_thought_via_multi_strength(self):
        question = "Which recovery plan currently governs Aster Gate-87?"
        corpus = [
            "source_id=s-a | effective_date=2026-11-20 | Aster Gate-87 uses RC-832.",
            "source_id=s-b | effective_date=2026-11-20 | Aster Gate-87 uses RC-190.",
        ]
        verify_trace = {
            "policy": "fate_verified", "decision": "abstain",
            "reason": "one_or_more_facets_unverified", "question": question,
            "facets": [{"question": question, "decision": "abstain", "reason": "forward_signal_tie"}],
            "sources": [],
        }
        released = self._official_ask(question, corpus, verify_trace, "RC-832")
        # Multi-strength integration may release a determinate thought; reverse
        # facet failure alone is not an emission gate.
        self.assertEqual(released["decision"], "answer")
        self.assertEqual(released["reason"], "fate_integrated_answer")
        self.assertIn("RC-832", released["answer"])
        final = released["fate_coverage"]["fate_final"]
        self.assertEqual(final["authority"], "fate")
        self.assertEqual(final["decision"], "answer")
        self.assertTrue(final["channels"]["model_thought"])
        self.assertEqual(released["model_thought"], "RC-832")

    def test_divergent_dual_strength_indexes_match_finch_wren_ilex(self):
        finch_q = "Who is the current controller for Finch Ledger-13?"
        finch = [
            "source_id=s-a | authority=operations-register | effective_date=2026-11-20 | Finch Ledger-13: authorized value = Tala Noor.",
            "source_id=s-b | authority=operations-register | effective_date=2026-11-20 | Finch Ledger-13: authorized value = Enzo Vale.",
        ]
        self.assertEqual(divergent_dual_strength_indexes(finch_q, finch), [0, 1])
        wren_q = "Which retention policy is current for Wren Schema-51?"
        wren = [
            "source_id=s-old | authority=operations-register | effective_date=2026-11-18 | Wren Schema-51: authorized value = RT-327.",
            "source_id=s-new | authority=operations-register | effective_date=2026-11-22 | supersedes=s-old | Wren Schema-51: authorized value = RT-723. This record explicitly supersedes s-old for the same attribute.",
        ]
        self.assertEqual(divergent_dual_strength_indexes(wren_q, wren), [])
        ilex_q = "What is the standby schedule for Ilex Station-56?"
        ilex = [
            "source_id=s-near | authority=operations-register | effective_date=2026-11-20 | Ilex Station-65 uses schedule ST-642.",
            "source_id=s-exact | authority=operations-register | effective_date=2026-11-20 | Ilex Station-56 uses schedule ST-246.",
        ]
        self.assertEqual(divergent_dual_strength_indexes(ilex_q, ilex), [])

    def _official_ask_real_reinforce(self, question, corpus, verify_trace, thought, complete_result):
        document = {"title": "Register", "version": "v1", "effective_date": "",
                    "revision_id": "rev", "lines": corpus}
        result = {"decision": "abstain", "answer": "withheld", "citation": None}
        timeline = []

        def fake_organize(_trace, _row, _session, corpus_, _question, include_indexes=None, **_kwargs):
            organized = [{"id": index, "text": corpus_[index]} for index in range(len(corpus_))]
            return organized, {"status": "called", "decision": "abstain",
                               "reason": "insufficient_or_conflicting_evidence",
                               "sources": [], "judge_called": True, "judge_attempts": 1}

        def fake_answer(_question, _primary, _evidence, **_kwargs):
            timeline.append("model_thought")
            return {"decision": "complete", "answer": thought, "sources": verify_trace.get("sources") or []}

        def fake_complete(row, session, corpus_, question_, *, judge=None, recheck=None,
                          synthesize=False, include_indexes=None, **_kwargs):
            timeline.append("complete")
            timeline.append(tuple(include_indexes or ()))
            return dict(complete_result)

        def fake_process(_question, _corpus, _responses, **_kwargs):
            # v4: this is where the model thought enters — as a signal, not a Writer.
            timeline.append("model_thought")
            return {"ok": True, "answer_draft": thought, "leading": None,
                    "phase": "test_process"}

        with patch("valhalla_server.evidence.verify", return_value=dict(verify_trace)), \
             patch("valhalla_server.evidence.organize_official_evidence", side_effect=fake_organize), \
             patch("valhalla_server.evidence.local_answer", side_effect=fake_answer), \
             patch("valhalla_server.evidence.complete", side_effect=fake_complete), \
             patch("valhalla_server.evidence.process_question_with_llm", side_effect=fake_process):
            released = _ask_fate_verified(
                result, None, {"engine": {}, "document": document}, corpus,
                {}, question, (question,), False, None,
            )
        released["_timeline"] = timeline
        return released

    def test_dual_strength_reinforcement_runs_after_model_thought(self):
        question = "Who is the current controller for Finch Ledger-13?"
        corpus = [
            "source_id=s-a | authority=operations-register | effective_date=2026-11-20 | Finch Ledger-13: authorized value = Tala Noor.",
            "source_id=s-b | authority=operations-register | effective_date=2026-11-20 | Finch Ledger-13: authorized value = Enzo Vale.",
        ]
        verify_trace = {
            "policy": "fate_verified", "decision": "answer",
            "reason": "all_facets_fate_verified", "question": question,
            "facets": [{"question": question, "decision": "answer",
                        "reason": "bidirectional_fate_support", "source_index": 1}],
            "sources": [1],
        }
        released = self._official_ask_real_reinforce(
            question, corpus, verify_trace, "Enzo Vale",
            {"decision": "abstain", "reason": "insufficient_or_conflicting_evidence",
             "sources": [], "judge_called": True, "judge_attempts": 1},
        )
        self.assertEqual(released["_timeline"][0], "model_thought")
        self.assertIn("complete", released["_timeline"])
        self.assertEqual(released["decision"], "answer")
        self.assertEqual(released["reason"], "fate_integrated_answer")
        self.assertIn("Enzo Vale", released["answer"])
        final = released["fate_coverage"]["fate_final"]
        self.assertEqual(final["authority"], "fate")
        self.assertTrue(final["channels"]["dual_strength_reinforcement"])
        self.assertTrue(final["channels"]["multi_strength_unresolved"])
        self.assertTrue(final["channels"]["model_thought"])

    def test_unverified_path_still_records_thought_without_emit(self):
        question = "Which recovery plan currently governs Aster Gate-87?"
        corpus = [
            "source_id=s-a | effective_date=2026-11-20 | Aster Gate-87 uses RC-832.",
            "source_id=s-b | effective_date=2026-11-20 | Aster Gate-87 uses RC-190.",
        ]
        verify_trace = {
            "policy": "fate_verified", "decision": "abstain",
            "reason": "one_or_more_facets_unverified", "question": question,
            "facets": [{"question": question, "decision": "abstain", "reason": "forward_signal_tie"}],
            "sources": [],
        }
        released = self._official_ask_real_reinforce(
            question, corpus, verify_trace, "RC-832",
            {"decision": "abstain", "reason": "insufficient_or_conflicting_evidence",
             "sources": [], "judge_called": True, "judge_attempts": 1},
        )
        self.assertEqual(released["_timeline"][0], "model_thought")
        self.assertEqual(released["decision"], "answer")
        self.assertEqual(released["reason"], "fate_integrated_answer")
        self.assertIn("RC-832", released["answer"])
        final = released["fate_coverage"]["fate_final"]
        self.assertTrue(final["channels"]["model_thought"])
        self.assertEqual(released["model_thought"], "RC-832")

    def test_resolved_supersession_and_single_exact_do_not_trigger_reinforcement(self):
        wren_q = "Which retention policy is current for Wren Schema-51?"
        wren = [
            "source_id=s-old | authority=operations-register | effective_date=2026-11-18 | Wren Schema-51: authorized value = RT-327.",
            "source_id=s-new | authority=operations-register | effective_date=2026-11-22 | supersedes=s-old | Wren Schema-51: authorized value = RT-723. This record explicitly supersedes s-old for the same attribute.",
        ]
        wren_trace = {
            "policy": "fate_verified", "decision": "answer",
            "reason": "all_facets_fate_verified", "question": wren_q,
            "facets": [{"question": wren_q, "decision": "answer",
                        "reason": "bidirectional_fate_support", "source_index": 1}],
            "sources": [1],
        }
        wren_out = self._official_ask_real_reinforce(
            wren_q, wren, wren_trace, "The current retention policy is RT-723.",
            {"decision": "answer", "reason": "selected_complete_source_evidence",
             "sources": [1], "judge_called": True, "judge_attempts": 1},
        )
        self.assertEqual(wren_out["_timeline"], ["model_thought"])
        self.assertEqual(wren_out["decision"], "answer")
        self.assertIn("RT-723", wren_out["answer"])
        self.assertFalse(wren_out["fate_coverage"]["fate_final"]["channels"]["dual_strength_reinforcement"])

        ilex_q = "What is the standby schedule for Ilex Station-56?"
        ilex = [
            "source_id=s-near | authority=operations-register | effective_date=2026-11-20 | Ilex Station-65 uses schedule ST-642.",
            "source_id=s-exact | authority=operations-register | effective_date=2026-11-20 | Ilex Station-56 uses schedule ST-246.",
        ]
        ilex_trace = {
            "policy": "fate_verified", "decision": "answer",
            "reason": "all_facets_fate_verified", "question": ilex_q,
            "facets": [{"question": ilex_q, "decision": "answer",
                        "reason": "bidirectional_fate_support", "source_index": 1}],
            "sources": [1],
        }
        ilex_out = self._official_ask_real_reinforce(
            ilex_q, ilex, ilex_trace, "Ilex Station-56 uses schedule ST-246.",
            {"decision": "answer", "reason": "selected_complete_source_evidence",
             "sources": [1], "judge_called": True, "judge_attempts": 1},
        )
        self.assertEqual(ilex_out["_timeline"], ["model_thought"])
        self.assertEqual(ilex_out["decision"], "answer")
        self.assertIn("ST-246", ilex_out["answer"])
        self.assertFalse(ilex_out["fate_coverage"]["fate_final"]["channels"]["dual_strength_reinforcement"])

    def test_apply_reinforcement_records_multi_strength_comparison(self):
        question = "Who is the current controller for Finch Ledger-13?"
        corpus = [
            "source_id=s-a | authority=operations-register | effective_date=2026-11-20 | Finch Ledger-13: authorized value = Tala Noor.",
            "source_id=s-b | authority=operations-register | effective_date=2026-11-20 | Finch Ledger-13: authorized value = Enzo Vale.",
        ]
        called = {}

        def fake_complete(row, session, corpus_, question_, *, judge=None, recheck=None,
                          synthesize=False, include_indexes=None):
            called["include_indexes"] = list(include_indexes or [])
            called["synthesize"] = synthesize
            return {"decision": "abstain", "reason": "insufficient_or_conflicting_evidence",
                    "sources": [], "judge_called": True, "judge_attempts": 2}

        with patch("valhalla_server.evidence.complete", side_effect=fake_complete):
            completion, triggered = apply_dual_strength_reinforcement(
                {}, {}, corpus, question, {"status": "called", "reason": "prior"},
            )
        self.assertTrue(triggered)
        self.assertTrue(completion["dual_strength_reinforcement"])
        self.assertTrue(completion["multi_strength_reinforcement"])
        self.assertEqual(set(completion["dual_strength_indexes"]), {0, 1})
        self.assertEqual(set(called["include_indexes"]), {0, 1})
        self.assertFalse(called["synthesize"])
        self.assertEqual(completion["multi_strength_comparison"]["kind"], "multi_strength_comparison")
        self.assertGreaterEqual(completion["multi_strength_comparison"]["n_strong"], 2)


if __name__ == "__main__":
    unittest.main()
