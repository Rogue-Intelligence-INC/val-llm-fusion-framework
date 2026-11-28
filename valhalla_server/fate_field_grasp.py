"""Signal-first field readout experiment, without text matching or a decoder.

Highest field selects the primary signal. Native graph links and positive
reconstructed interactions add bounded support. Line binding is still coarse:
signals -> fragment ranges -> native-nominated source lines, not signal -> fact.
"""
from collections import defaultdict
from valhalla_server.fate_field import observe, signal_id, neutral, pair_force, finite
from valhalla_server.fate_approx import resolve_approx

VERSION='signal-first-field-grasp-v1'
SETTINGS={'primary_weight':1.,'association_cap':.25,'interaction_cap':.25,
          'max_association_signals':1,'max_interaction_signals':1}


def graph_links(fragment, allowed):
    """Translate native connections at the boundary; never guess ambiguous IDs."""
    cells=fragment.get('stem_cells') or [];names=defaultdict(set);valid=[]
    for c in cells:
        try:sid=signal_id(c.get('data_signature'))
        except (ValueError,AttributeError):continue
        if sid not in allowed:continue
        valid.append((c,sid))
        if c.get('cell_id') is not None:names[c['cell_id']].add(sid)
    edges={};ambiguous=0;missing=0
    for c,sid in valid:
        explicit='signal_connections' in c
        for link in c.get('signal_connections' if explicit else 'connections') or []:
            if not isinstance(link,(list,tuple)) or len(link)!=2:continue
            target,w=link
            if not finite(w) or w<=0:continue
            if explicit:
                resolved=target if target in allowed else None
            elif len(names.get(target,()))==1:
                resolved=next(iter(names[target]))
            else:
                ambiguous+=len(names.get(target,()))>1;missing+=not names.get(target)
                continue
            if resolved not in allowed or resolved==sid:continue
            key=tuple(sorted((sid,resolved)))
            edges[key]=max(edges.get(key,0.),w)
    return edges,{'ambiguous_native_links_dropped':ambiguous,'missing_native_links_dropped':missing}


def resolve_grasp(row,corpus,session,*,supplements=True):
    obs=observe(row,session)
    fragments=[f for f in obs['fragments'] if f['native_activation']>0 and f.get('nodes')]
    possibilities=[(n,f) for f in fragments for n in f['nodes']]
    base={'policy':VERSION,'settings':dict(SETTINGS),'score_is_probability':False,
          'grasp_order':'maximum_field_then_association_and_positive_interaction',
          'measurement':'reconstructed_exported_fragment_state',
          'line_binding':'fragment_range_then_native_candidate_readout',
          'supplements_enabled':supplements,'association_signals':[],'interaction_signals':[],
          'answer':"I don't know.",'mode':'field_grasp_abstain','source_index':None,
          'primary_signal':None,'candidates':[]}
    if not possibilities:return {**base,'reason':'no_question_activated_physical_signals'}
    # Field is primary, not a bonus on the native candidate ranking.
    possibilities.sort(key=lambda x:(-x[0]['field_strength'],-x[1]['native_activation'],
                       x[0]['signal_id'],x[1]['signal_id'],x[0]['state_id']))
    anchor,carrier=possibilities[0];sid=anchor['signal_id']
    nodes={n['signal_id']:n for n in carrier['nodes']}
    raw=session.get('fragments') or (session.get('snapshot') or {}).get('fragments') or []
    # Match the carrier by signal identity and source range, not a legacy name.
    from valhalla_server.fate_field import fragment_signal_id
    matching=[f for f in raw if fragment_signal_id(f)==carrier['signal_id'] and
              f.get('line_start')==carrier['line_start'] and f.get('line_end')==carrier['line_end']]
    links={};quality={'ambiguous_native_links_dropped':0,'missing_native_links_dropped':0}
    for f in matching:
        edges,q=graph_links(f,set(nodes))
        for edge,w in edges.items():links[edge]=max(links.get(edge,0.),w)
        for key,value in q.items():quality[key]+=value
    association=[]
    for (a,b),w in links.items():
        if sid in (a,b):association.append({'signal_id':b if a==sid else a,'native_link_strength':w})
    association.sort(key=lambda v:(-v['native_link_strength'],v['signal_id']))
    assoc_selected=association[:SETTINGS['max_association_signals']] if supplements else []
    interactions=[];repulsive=0
    root=carrier['neutral_root']
    for target,n in nodes.items():
        if target==sid:continue
        force,vector=pair_force(anchor,n,root)
        if not finite(force) or not all(map(finite,vector)):continue
        repulsive+=force<0
        if force>0:interactions.append({'signal_id':target,'signed_attraction':force,'force_vector':vector})
    interactions.sort(key=lambda v:(-v['signed_attraction'],v['signal_id']))
    inter_selected=interactions[:SETTINGS['max_interaction_signals']] if supplements else []
    assoc_map={v['signal_id']:v['native_link_strength']/association[0]['native_link_strength'] for v in assoc_selected}
    inter_map={v['signal_id']:v['signed_attraction']/interactions[0]['signed_attraction'] for v in inter_selected}
    cs=resolve_approx(row,corpus,top_k=10)['candidates']
    for c in cs:
        local=[f for f in fragments if type(f['line_start']) is int and type(f['line_end']) is int
               and f['line_start']<=c['source_index']<=f['line_end']]
        signals={n['signal_id'] for f in local for n in f['nodes']}
        c['primary_present']=sid in signals
        c['association_support']=max((assoc_map.get(s,0.) for s in signals),default=0.)
        c['interaction_support']=max((inter_map.get(s,0.) for s in signals),default=0.)
        # One supplemental vote per signal, even when two mechanisms support it.
        supplement_weights={s:max(SETTINGS['association_cap']*assoc_map.get(s,0.),
                                 SETTINGS['interaction_cap']*inter_map.get(s,0.))
                            for s in signals&(assoc_map.keys()|inter_map.keys())}
        c['physical_weight']=SETTINGS['primary_weight']*c['primary_present']+sum(supplement_weights.values())
        c['supplemental_signal_weights']=dict(sorted(supplement_weights.items()))
        c['supporting_signal_ids']=sorted(signals&({sid}|assoc_map.keys()|inter_map.keys()))
    # Native scores only choose a line within the physical selection/ties.
    cs.sort(key=lambda c:(-c['physical_weight'],-c['fate_score'],c['source_index']))
    top=cs[0] if cs else None
    accept=bool(top and top['primary_present'])
    return {**base,'answer':top['text'] if accept else "I don't know.",
            'mode':'field_grasp_answer' if accept else 'field_grasp_abstain',
            'source_index':top['source_index'] if accept else None,
            'reason':'primary_signal_source_readout' if accept else 'primary_has_no_nominated_source_line',
            'primary_signal':{'signal_id':sid,'field_strength':anchor['field_strength'],
                              'carrier_signal_id':carrier['signal_id']},
            'association_signals':assoc_selected,'interaction_signals':inter_selected,
            'available_native_associations':len(association),'available_positive_interactions':len(interactions),
            'repulsive_interactions_excluded':repulsive,'link_quality':quality,'candidates':cs[:3]}
