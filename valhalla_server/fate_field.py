"""Experimental internal-field observer and gate. No text matching or decoder.

Forces are reconstructed from exported fragment states using stem-cell's CPU
equation, NOT recorded live query-time forces. Native fragment activations
condition the readout on the question. Cells do not yet have line-level binding.
"""
import hashlib
import json
import math
from collections import Counter

from valhalla_server.fate_approx import resolve_approx

VERSION = 'internal-field-signal-id-v3'
SETTINGS = {'top_nodes': 32, 'support_weight': .25}


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def signal_id(signature):
    """Exact signal-pattern identity, not a cell name or an event/occurrence ID.

    Geometry and strength are state, not identity. No quantization or fuzzy hash.
    This observer-derived ID is not a native-engine-issued signal ID.
    """
    if not isinstance(signature, list) or not signature or not all(map(finite, signature)):
        raise ValueError('Signal identity requires a finite nonempty signature')
    values=[(0.0 if v==0 else float(v)).hex() for v in signature]
    raw=json.dumps(['fate-signal-pattern-v1',values],separators=(',',':')).encode()
    return 'sig_'+hashlib.sha256(raw).hexdigest()


def _state_id(cell):
    return hashlib.sha256(json.dumps([cell['signal_id'],cell['field_strength'],cell['position']],
                                    separators=(',',':')).encode()).hexdigest()


def fragment_signal_id(fragment):
    patch=fragment.get('patch_vector')
    if isinstance(patch,list) and patch and all(map(finite,patch)):
        return signal_id(patch)
    ids=sorted({signal_id(c['data_signature']) for c in fragment.get('stem_cells') or []
                if isinstance(c,dict) and isinstance(c.get('data_signature'),list)
                and c['data_signature'] and all(map(finite,c['data_signature']))})
    raw=json.dumps(['fate-signal-group-v1',ids],separators=(',',':')).encode()
    return 'sig_group_'+hashlib.sha256(raw).hexdigest()


def as_signal_input(row, session):
    """Boundary adapter: discard legacy names after importing activation ties."""
    g=row.get('fate_grasp') or {}
    ids,scores=g.get('selected_fragments') or [],g.get('fragment_scores') or []
    valid=len(ids)==len(scores) and len(set(ids))==len(ids)
    activations=dict(zip(ids,scores)) if valid else {}
    fragments=session.get('fragments') or (session.get('snapshot') or {}).get('fragments') or []
    names=Counter(f.get('id') for f in fragments)
    converted=[];grasp={}
    for f in fragments:
        name=f.get('id')
        if names[name]!=1 or name not in activations or not finite(activations[name]):continue
        sid=fragment_signal_id(f)
        grasp[sid]=max(grasp.get(sid,float('-inf')),activations[name])
        converted.append({**{k:f.get(k) for k in ('line_start','line_end','patch_vector','triple_fate_slice')},
            'signal_id':sid,'stem_cells':[
                {k:c[k] for k in ('field_strength','position','data_signature') if k in c}
                for c in f.get('stem_cells') or [] if isinstance(c,dict)]})
    return {'fate_grasp':{k:v for k,v in g.items() if k not in {'selected_fragments','fragment_scores'}},
            'fog_decision':row.get('fog_decision'),
            'signal_grasp':[{'signal_id':sid,'activation':grasp[sid]} for sid in sorted(grasp)]}, {
            'corpus':session.get('corpus') or [],'fragments':converted}


def neutral(coefs):
    if not isinstance(coefs, (list, tuple)) or len(coefs) != 3 or not all(map(finite, coefs)):
        raise ValueError('Missing/invalid native cluster equation')
    a, b, c = coefs
    if abs(a) < 1e-12:
        return -c/b if abs(b) >= 1e-12 else 1.0
    d = b*b-4*a*c
    return -b/(2*a) if d < 0 else min((-b-math.sqrt(d))/(2*a), (-b+math.sqrt(d))/(2*a))


def pair_force(a, b, root):
    """Matches CPU similarity, distance guards and signed attraction exactly."""
    sa, sb = a['data_signature'], b['data_signature']
    n = min(len(sa), len(sb))
    aa, bb = sum(v*v for v in sa[:n]), sum(v*v for v in sb[:n])
    sim = ((sum(x*y for x,y in zip(sa, sb))/(math.sqrt(aa)*math.sqrt(bb))+1)/2
           if aa >= 1e-10 and bb >= 1e-10 else 0.0)
    delta = [y-x for x,y in zip(a['position'], b['position'])]
    d2 = sum(v*v for v in delta)
    f = (sim-root)*a['field_strength']*b['field_strength']/(d2+.1)
    return f, [f*v/math.sqrt(d2+.01) for v in delta]


def _cells(fragment):
    nodes = []; seen = set(); rejected = 0; duplicates = 0
    for c in fragment.get('stem_cells') or []:
        if (not isinstance(c, dict) or not finite(c.get('field_strength')) or
                c['field_strength'] <= 0 or
                any(not isinstance(c.get(k), list) or not c[k] or not all(map(finite,c[k]))
                    for k in ('position', 'data_signature'))):
            rejected += 1; continue
        # ID is not an independent vote. Exact repeated physical states collapse.
        key = json.dumps([c['field_strength'],c['position'],c['data_signature']], separators=(',',':'))
        if key in seen:
            duplicates += 1; continue
        seen.add(key)
        node={k:c[k] for k in ('field_strength','position','data_signature')}
        node['signal_id']=signal_id(c['data_signature']);node['state_id']=_state_id(node)
        nodes.append(node)
    # One vote per signal pattern. Retain strongest physical instance; tie-break
    # by signal/state content. Neither cell_id nor input order may affect this.
    nodes.sort(key=lambda c: (-c['field_strength'],c['signal_id'],c['state_id']))
    unique={}
    for node in nodes:unique.setdefault(node['signal_id'],node)
    return list(unique.values()), {'duplicate_states_removed': duplicates,
                   'duplicate_signal_instances_removed':len(nodes)-len(unique),
                   'invalid_states_removed': rejected}


def observe_fragment(fragment, activation):
    result = {'signal_id': fragment_signal_id(fragment), 'line_start':fragment.get('line_start'),
              'line_end':fragment.get('line_end'), 'native_activation':activation,
              'ready':False, 'branches':[], 'formula_score':0.0}
    nodes, quality = _cells(fragment); result.update(quality)
    result['available_nodes'] = len(nodes)
    if not nodes:
        return {**result, 'reason':'no_fragment_local_physical_states'}
    eq = fragment.get('triple_fate_slice') or {}
    try:
        root = neutral(eq.get('cluster_coefs'))
    except ValueError:
        return {**result, 'reason':'no_native_equation'}
    threshold = eq.get('cluster_threshold')
    if not finite(threshold) or threshold <= 0:
        return {**result, 'reason':'invalid_native_threshold'}
    # Bounded observer cost. This is an induced subgraph, not the full force sum.
    nodes = nodes[:SETTINGS['top_nodes']]
    edges = []; pos=neg=0.; fieldmax = nodes[0]['field_strength']
    for i, a in enumerate(nodes):
        for j in range(i+1,len(nodes)):
            f, vector = pair_force(a,nodes[j],root)
            if not finite(f) or not all(map(finite,vector)):
                return {**result,'reason':'nonfinite_reconstructed_force'}
            pos += max(0.,f); neg += max(0.,-f)
            edges.append({'from_signal_id':a['signal_id'],'to_signal_id':nodes[j]['signal_id'],
                          'signed_attraction':f,'force_vector':vector})
    gs = [c['field_strength']/fieldmax for c in nodes]
    top_two = min(gs[:2]) if len(gs)>=2 else 0.
    strong = [v for v in gs if (v-1)**2 < threshold]
    mean = sum(gs)/len(gs)
    medium = [v for v in gs if v>=mean]
    attraction = pos/(pos+neg) if pos+neg else 0.
    repulsion = neg/(pos+neg) if pos+neg else 0.
    positive = [e['signed_attraction'] for e in edges if e['signed_attraction']>0]
    edge_mean = sum(positive)/len(positive) if positive else 0.
    strong_edges = [e for e in edges if e['signed_attraction']>0 and e['signed_attraction']>=edge_mean]
    # Physical interaction is distinct from connection metadata. Do not call it entanglement.
    if len(strong)>=2: result['branches'].append('two_strong_fields')
    if len(medium)>=3: result['branches'].append('several_above_mean_fields')
    if strong_edges and attraction>repulsion: result['branches'].append('attraction_dominant_interaction')
    score = (top_two+sum(gs)/len(gs)+attraction-repulsion)/3
    # Alternative signal paths, not an attraction veto over every path.
    # Repulsion still subtracts from the score. Branch names describe physical
    # patterns, not confirmed semantic agreement between source statements.
    ready = len(nodes)>=2 and bool(result['branches'])
    return {**result,'ready':ready,'reason':'ready' if ready else 'no_field_pattern',
            'neutral_root':root,'native_threshold':threshold,'observed_nodes':len(nodes),
            'truncated_nodes':result['available_nodes']-len(nodes),'top_two_strength':top_two,
            'mean_relative_field':mean,'attraction_share':attraction,'repulsion_share':repulsion,
            'positive_pair_count':len(positive),'negative_pair_count':sum(e['signed_attraction']<0 for e in edges),
            'formula_score':score,'nodes':nodes,
            'strongest_edges':sorted(edges,key=lambda e:(-abs(e['signed_attraction']),
                                  e['from_signal_id'],e['to_signal_id']))[:12]}


def observe(row, session):
    if 'signal_grasp' not in row:
        row,session=as_signal_input(row,session)
    entries=row.get('signal_grasp') or []
    valid=len({e.get('signal_id') for e in entries})==len(entries)
    activations={e.get('signal_id'):e.get('activation') for e in entries} if valid else {}
    # Recompute signal IDs rather than trusting client-supplied identities.
    observations=[observe_fragment(f,activations[f['signal_id']]) for f in session.get('fragments') or []
                  if f.get('signal_id')==fragment_signal_id(f) and f.get('signal_id') in activations
                  and finite(activations[f['signal_id']])]
    observations.sort(key=lambda f:(f['signal_id'],f['line_start'] or 0,f['line_end'] or 0))
    return {'version':VERSION,'measurement':'reconstructed_exported_fragment_state',
            'question_conditioning':'native_fragment_activation_only',
            'force_formula':'(signature_similarity - native_root)*field_i*field_j/(distance_squared+0.1)',
            'settings':dict(SETTINGS),'fragments':observations,
            'identity_policy':'exact_signature_pattern_v1',
            'identity_issuer':'external_observer_not_native_engine',
            'legacy_ids_used_for_scoring':False,
            'legacy_fragment_ids_used_at_transport_boundary':True,
            'missing_query_time_force_trace':True,'cell_to_line_binding':'fragment_range_only',
            'shared_snapshot_rehydration_used':False,'score_is_probability':False}


def resolve_field(row, corpus, session, *, observation=None, interaction=True):
    obs=observation if observation is not None else observe(row,session)
    cs=resolve_approx(row,corpus,top_k=10)['candidates']
    maximum=max((c['fate_score'] for c in cs),default=0.)
    activation_max=max((max(0.,f['native_activation']) for f in obs['fragments']),default=0.)
    for c in cs:
        fs=[f for f in obs['fragments'] if type(f['line_start']) is int and type(f['line_end']) is int
            and f['line_start']<=c['source_index']<=f['line_end'] and
            (f['ready'] if interaction else f.get('observed_nodes',0)>=2)]
        support=max((f['formula_score']*max(0.,f['native_activation'])/activation_max
                     for f in fs),default=0.) if activation_max else 0.
        c['field_support']=support if interaction else 0.
        c['supporting_signal_ids']=sorted({f['signal_id'] for f in fs})
        c['field_rank_score']=(c['fate_score']/maximum if maximum>0 else 0.)+SETTINGS['support_weight']*c['field_support']
        c['field_ready']=bool(fs)
    cs.sort(key=lambda c:(-c['field_rank_score'],c['source_index']))
    top=cs[0] if cs else None
    g=row.get('fate_grasp') or {}
    relative_required=g.get('alg_delta_rel')
    margin=(top['field_rank_score']-cs[1]['field_rank_score'])/max(abs(top['field_rank_score']),1e-12) if len(cs)>1 else 1.
    accept=bool(top and top['field_ready'] and finite(relative_required) and margin>=relative_required)
    return {'answer':top['text'] if accept else "I don't know.",
            'mode':'internal_field_answer' if accept else 'internal_field_abstain',
            'policy':VERSION,'source_index':top['source_index'] if accept else None,
            'relative_margin':margin,'native_required_margin':relative_required,
            'reason':'supported_separated_candidate' if accept else 'missing_support_or_separation',
            'candidates':cs[:3],'score_is_probability':False,
            'observation_sha256':hashlib.sha256(json.dumps(obs,sort_keys=True).encode()).hexdigest()}
