"""Experimental externally fitted Fate candidate gate; no LLM or gold at inference.

Feature vector is Fate algebra only (strength + margin). Lexical / entity /
topic field-match dimensions are held at zero — they are not Fate.
"""
import math
from valhalla_server.fate_approx import resolve_approx

FEATURES = ['fate_strength', 'fate_margin', 'question_similarity', 'entity_match',
            'attribute_match', 'competing_values', 'time_match']


def features(row, corpus, question):
    del question  # lexical question matching is not Fate strength
    cs = resolve_approx(row, corpus, top_k=10)['candidates']
    for c in cs:
        other = [x['fate_score'] for x in cs if x['source_index'] != c['source_index']]
        margin = (
            (c['fate_score'] - max(other)) / max(abs(c['fate_score']), 1e-8)
            if other else 1.0
        )
        # Fate-only: strength + margin. Remaining slots stay 0 (legacy indices).
        c['signals'] = [
            min(3.0, max(-3.0, c['fate_score'])) / 3,
            max(-1.0, min(1.0, margin)),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    return cs


def resolve_fitted(row, corpus, question, model):
    chosen_features = model['feature_indices']
    if (len(model['weights']) != len(chosen_features) or
            any(type(i) is not int or not 0 <= i < len(FEATURES) for i in chosen_features)):
        raise ValueError('Invalid fitted coefficient dimensions')
    if not all(math.isfinite(v) for v in [model['bias'], *model['weights'], model['threshold']]):
        raise ValueError('Nonfinite fitted model')
    if not 0 <= model['threshold'] <= 1:
        raise ValueError('Threshold must be between zero and one')
    candidates = features(row, corpus, question)
    for c in candidates:
        z = model['bias'] + sum(w * c['signals'][i] for w, i in zip(model['weights'], chosen_features))
        if not math.isfinite(z):
            raise ValueError('Nonfinite fitted score')
        c['fitted_score'] = 1 / (1 + math.exp(-max(-50, min(50, z))))
    candidates.sort(key=lambda x: (-x['fitted_score'], -x['fate_score'], x['source_index']))
    accept = bool(candidates) and candidates[0]['fitted_score'] >= model['threshold']
    return {
        'status': 'answer' if accept else 'abstain',
        'answer': candidates[0]['text'] if accept else "I don't know.",
        'source_index': candidates[0]['source_index'] if accept else None,
        'candidates': candidates[:3],
        'original_engine_decision': (row.get('fog_decision') or {}).get('decision'),
        'score_is_calibrated_probability': False,
        'policy': 'external_fitted_gate_v1',
    }
