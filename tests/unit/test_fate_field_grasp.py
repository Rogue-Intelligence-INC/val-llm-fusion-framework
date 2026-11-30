import copy
import unittest
from tests.unit import _helpers
from tests.unit.test_fate_field import fragment
from valhalla_server.fate_field import signal_id
from valhalla_server.fate_field_grasp import graph_links,resolve_grasp


def sample():
    a=fragment();b=fragment();b.update(id='seg_1',line_start=1,line_end=1)
    for c in b['stem_cells']:c['field_strength']=2.;c['data_signature']=[.8,c['position'][0]]
    row={'fate_grasp':{'selected_fragments':['seg_0','seg_1'],'fragment_scores':[1.,.5],
                      'candidate_indices':[0,1],'candidate_scores':[10.,1.],'alg_delta_rel':.02}}
    return row,['native top','physical top'],{'fragments':[a,b]}


class GraspTests(unittest.TestCase):
    def test_highest_field_beats_global_native_rank(self):
        row,corpus,s=sample();r=resolve_grasp(row,corpus,s)
        self.assertEqual(r['answer'],'physical top')
        self.assertEqual(r['primary_signal']['field_strength'],2.)

    def test_only_question_activated_fragments(self):
        row,corpus,s=sample();row['fate_grasp']['fragment_scores'][1]=-1
        self.assertEqual(resolve_grasp(row,corpus,s)['answer'],'native top')

    def test_positive_interactions_supplement_but_repulsion_does_not(self):
        row,corpus,s=sample();r=resolve_grasp(row,corpus,s)
        self.assertTrue(r['interaction_signals'])
        for f in s['fragments']:f['triple_fate_slice']['cluster_coefs']=[1,-2,1]
        r=resolve_grasp(row,corpus,s)
        self.assertFalse(r['interaction_signals']);self.assertGreater(r['repulsive_interactions_excluded'],0)

    def test_native_links_are_translated_to_signal_ids_and_ambiguous_dropped(self):
        f=fragment();a,b=f['stem_cells'][:2]
        a['connections']=[[b['cell_id'],.9]]
        allowed={signal_id(c['data_signature']) for c in f['stem_cells']}
        edges,q=graph_links(f,allowed);self.assertEqual(len(edges),1)
        f['stem_cells'][2]['cell_id']=b['cell_id']
        edges,q=graph_links(f,allowed);self.assertFalse(edges)
        self.assertEqual(q['ambiguous_native_links_dropped'],1)

    def test_association_is_added_and_supplements_can_be_disabled(self):
        row,corpus,s=sample();cells=s['fragments'][1]['stem_cells']
        for c in cells:c['connections']=[[x['cell_id'],1.] for x in cells if x is not c]
        r=resolve_grasp(row,corpus,s);self.assertTrue(r['association_signals'])
        r=resolve_grasp(row,corpus,s,supplements=False)
        self.assertFalse(r['association_signals']);self.assertFalse(r['interaction_signals'])

    def test_no_source_or_no_signal_abstains(self):
        row,corpus,s=sample();row['fate_grasp']['candidate_indices']=[0];row['fate_grasp']['candidate_scores']=[10.]
        self.assertEqual(resolve_grasp(row,corpus,s)['mode'],'field_grasp_abstain')
        self.assertEqual(resolve_grasp(row,corpus,{})['mode'],'field_grasp_abstain')

    def test_does_not_mutate_state_or_consult_gold(self):
        row,corpus,s=sample();before=copy.deepcopy(s);r=resolve_grasp(row,corpus,s)
        row['gold']={'answer':'invented'}
        self.assertEqual(r,resolve_grasp(row,corpus,s));self.assertEqual(before,s)

    def test_same_signal_in_both_supplement_channels_is_not_counted_twice(self):
        row,corpus,s=sample();f=s['fragments'][1];f['stem_cells']=f['stem_cells'][:2]
        a,b=f['stem_cells'];a['connections']=[[b['cell_id'],1.]];b['connections']=[[a['cell_id'],1.]]
        r=resolve_grasp(row,corpus,s)
        self.assertEqual(r['association_signals'][0]['signal_id'],r['interaction_signals'][0]['signal_id'])
        self.assertAlmostEqual(r['candidates'][0]['physical_weight'],1.25)


if __name__=='__main__':unittest.main()
