import copy
import unittest
from tests.unit import _helpers
from valhalla_server.fate_field import neutral, pair_force, observe, observe_fragment, resolve_field, signal_id, as_signal_input
from valhalla_server.answer_policy import resolve_answer


def fragment(coefs=(1,-2,.75)):
    return {'id':'seg_0','line_start':0,'line_end':0,
            'triple_fate_slice':{'cluster_coefs':list(coefs),'cluster_threshold':.01},
            'stem_cells':[{'cell_id':f'c{i}','position':[i*.1,0.],
                'data_signature':[1.,i*.01],'field_strength':1.,'connections':[]} for i in range(3)]}


class FieldTests(unittest.TestCase):
    def test_native_roots(self):
        self.assertAlmostEqual(neutral([1,-2,.75]),.5)
        self.assertEqual(neutral([0,2,-1]),.5)
        self.assertEqual(neutral([1,0,1]),0)
        with self.assertRaises(ValueError): neutral([float('nan'),0,0])

    def test_force_sign_vector_and_symmetry(self):
        a,b=fragment()['stem_cells'][:2]
        f,v=pair_force(a,b,.5); ff,vv=pair_force(b,a,.5)
        self.assertGreater(f,0); self.assertAlmostEqual(f,ff)
        self.assertGreater(v[0],0); self.assertAlmostEqual(v[0],-vv[0])
        b['data_signature']=[-1.,0.]
        self.assertLess(pair_force(a,b,.5)[0],0)

    def test_duplicate_state_is_not_an_independent_vote(self):
        f=fragment();f['stem_cells']=[f['stem_cells'][0]]*5
        r=observe_fragment(f,1.)
        self.assertEqual(r['available_nodes'],1)
        self.assertEqual(r['duplicate_states_removed'],4)
        self.assertFalse(r['ready'])

    def test_neutral_birth_root_does_not_fake_attraction(self):
        r=observe_fragment(fragment((1,-2,1)),1.)
        self.assertTrue(r['ready']);self.assertEqual(r['positive_pair_count'],0)
        self.assertIn('two_strong_fields',r['branches'])
        self.assertNotIn('attraction_dominant_interaction',r['branches'])

    def test_no_shared_snapshot_alias_rehydration(self):
        f=fragment();f['cell_ids']=['c0','c1'];cells=f.pop('stem_cells')
        row={'fate_grasp':{'selected_fragments':['seg_0'],'fragment_scores':[1.]}}
        r=observe(row,{'snapshot':{'fragments':[f],'stem_cells':cells}})
        self.assertFalse(r['fragments'][0]['ready'])
        self.assertFalse(r['shared_snapshot_rehydration_used'])

    def test_internal_policy_uses_only_native_nominations_and_no_text_or_gold(self):
        row={'fate_grasp':{'selected_fragments':['seg_0'],'fragment_scores':[1.],
                          'candidate_indices':[0],'candidate_scores':[1.], 'alg_delta_rel':.02}}
        s={'fragments':[fragment()]};r=resolve_field(row,['fact'],s)
        self.assertEqual(r['answer'],'fact')
        row['gold']={'answer':'different'}
        self.assertEqual(r,resolve_field(row,['fact'],s))
        self.assertEqual(resolve_field(row,['fact','outside'],{})['mode'],'internal_field_abstain')
        self.assertEqual(resolve_answer(row,['fact'],'anything','internal_field',session=s)['answer'],'fact')

    def test_state_inputs_unchanged(self):
        f=fragment();before=copy.deepcopy(f);observe_fragment(f,.5)
        self.assertEqual(before,f)

    def test_signal_identity_tracks_signature_not_geometry_or_name(self):
        f=fragment();a=observe_fragment(f,1.)
        for c in f['stem_cells']:
            c['cell_id']='all old ids collide'
            c['position']=[v+10 for v in c['position']]
            c['field_strength']*=2
        b=observe_fragment(f,1.)
        self.assertEqual({n['signal_id'] for n in a['nodes']},{n['signal_id'] for n in b['nodes']})
        self.assertEqual(signal_id([0.,1.]),signal_id([-0.,1]))
        self.assertNotEqual(signal_id([1.,0.]),signal_id([1.,1e-12]))

    def test_same_signal_at_different_positions_counts_once(self):
        f=fragment()
        for c in f['stem_cells']:c['data_signature']=[1.,0.]
        r=observe_fragment(f,1.)
        self.assertEqual(r['available_nodes'],1)
        self.assertEqual(r['duplicate_signal_instances_removed'],2)
        self.assertFalse(r['ready'])

    def test_old_id_and_order_changes_do_not_change_observation(self):
        f=fragment();a=observe_fragment(f,1.)
        for c in f['stem_cells']:c['cell_id']='renamed';c['connections']=[['unknown',999]]
        f['id']='another fragment';f['stem_cells'].reverse()
        self.assertEqual(a,observe_fragment(f,1.))

    def test_ambiguous_transport_name_is_not_silent_last_write_wins(self):
        row={'fate_grasp':{'selected_fragments':['seg_0'],'fragment_scores':[1.]}}
        self.assertEqual(observe(row,{'fragments':[fragment(),fragment()]})['fragments'],[])

    def test_signal_schema_works_after_all_cell_and_fragment_names_are_removed(self):
        import json
        row={'fate_grasp':{'selected_fragments':['seg_0'],'fragment_scores':[1.],
              'candidate_indices':[0],'candidate_scores':[1.], 'alg_delta_rel':.02}}
        s={'fragments':[fragment()]};sr,ss=as_signal_input(row,s)
        encoded=json.dumps([sr,ss])
        self.assertNotIn('cell_id',encoded);self.assertNotIn('seg_0',encoded)
        self.assertNotIn('selected_fragments',encoded)
        self.assertEqual(observe(row,s),observe(sr,ss))
        self.assertEqual(resolve_field(row,['fact'],s),resolve_field(sr,['fact'],ss))
        ss['fragments'][0]['signal_id']='forged'
        self.assertEqual(observe(sr,ss)['fragments'],[])


if __name__=='__main__': unittest.main()
