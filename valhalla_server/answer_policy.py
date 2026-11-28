"""Selectable native or fitted Fate answer policy, without a decoder call."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from valhalla_server import config
from valhalla_server.fate_signal_gate import FEATURES, resolve_fitted
from valhalla_server.hybrid import resolve_fate_answer


def select_policy(requested=None):
    name = config.ANSWER_POLICY if requested is None else requested
    if not isinstance(name, str) or name not in {'strict', 'fitted', 'internal_field', 'field_grasp'}:
        raise ValueError('answer_policy must be strict, fitted, internal_field or field_grasp')
    return name


@lru_cache(maxsize=4)
def load_model(path):
    raw = Path(path).read_bytes()
    model = json.loads(raw)
    if model.get('schema_version') != 1 or model.get('feature_names') != FEATURES:
        raise ValueError('Fate signal model schema/features do not match runtime')
    # Validate even when there are no candidates. Models are server-owned files.
    resolve_fitted({}, [], '', model)
    return model, hashlib.sha256(raw).hexdigest()


def resolve_answer(row, corpus, question, policy=None, *, model=None, session=None):
    name = select_policy(policy)
    fog = row.get('fog_decision') or {}
    if fog.get('reason') == 'fate_native_conflict':
        answer, mode = resolve_fate_answer('abstain', '', corpus, None)
        return {'answer': answer, 'mode': mode, 'policy': name, 'reason': 'fate_native_conflict',
                'native_conflict': (row.get('fate_grasp') or {}).get('conflict')}
    if name == 'strict':
        answer, mode = resolve_fate_answer((row.get('fog_decision') or {}).get('decision', ''),
                                         row.get('answer', ''), corpus, row.get('retrieval_corpus_idx'))
        return {'answer': answer, 'mode': mode, 'policy': 'strict'}
    if name == 'internal_field':
        from valhalla_server.fate_field import resolve_field
        return resolve_field(row, corpus, session or {})
    if name == 'field_grasp':
        from valhalla_server.fate_field_grasp import resolve_grasp
        return resolve_grasp(row,corpus,session or {})
    if model is None:
        model, fingerprint = load_model(str(config.FATE_SIGNAL_MODEL))
    else:
        fingerprint = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()
    result = resolve_fitted(row, corpus, question, model)
    return {**result, 'mode': 'fitted_answer' if result['status'] == 'answer' else 'fitted_abstain',
            'model_sha256': fingerprint, 'threshold': model['threshold']}


def response_corpus(body, fallback):
    """Candidate indices refer to the current engine response, including new input."""
    corpus = (body.get('session') or {}).get('corpus')
    return corpus if isinstance(corpus, list) else fallback
