"""Fresh varied native-only paired evaluation; fixed policy, resumable, no LLM."""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
from validation_core import RunStore,atomic_json,file_hash,digest,grade
from fate_grasp_varied_cases import generate,KINDS
from run_validation import Runtime,CONFIG
from valhalla_server.fate_field import observe
from valhalla_server.fate_field_grasp import resolve_grasp,SETTINGS,VERSION
from valhalla_server.answer_policy import resolve_answer
from valhalla_server.fate_approx import resolve_approx


def read_count(store):
    p=store.root/'call-count.json'
    if not p.exists():return 0
    x=json.loads(p.read_text(encoding='utf-8'))
    if x['identity_sha256']!=store.identity_hash:raise ValueError('Foreign call counter')
    return x['attempted_native_calls']


def infer(runtime,store,payload,case_id,phase):
    calls=read_count(store)
    if calls>=store.identity['hard_native_call_cap']:raise RuntimeError('Native call budget exhausted')
    # Count before sending, conservatively retaining interrupted calls.
    atomic_json(store.root/'call-count.json',{'identity_sha256':store.identity_hash,
        'attempted_native_calls':calls+1,'last_case':case_id,'last_phase':phase,'request_sha256':digest(payload)})
    return runtime.infer(payload)


def summarize(store):
    base=store.summarize();_,done=store.rows();metrics={};observations=Counter();checks=Counter();reviews=[]
    for case_id in done:
        r=json.loads(store._path(case_id).read_text(encoding='utf-8'))['result']
        for name,o in r['outputs'].items():
            g=o['grade']
            for scope in ['all','kind/'+r['kind'],'language/'+r['language'],'domain/'+r['domain']]:
                m=metrics.setdefault(scope+'/'+name,Counter())
                m['cases']+=1;m['correct']+=g['pass'] is True;m['answered']+=not g['abstained']
                m['correct_answers']+=g['pass'] is True and not g['abstained']
                m['correct_abstentions']+=g['pass'] is True and g['abstained']
                m['wrong_answers']+=g['pass'] is False and not g['abstained']
                m['review_answers']+=g['pass'] is None and not g['abstained']
                m['abstained']+=g['abstained']
            if g['review']:reviews.append({'id':case_id,'arm':name,'question':r['question'],
                'answer':o['answer'],'grade_reason':g['reason']})
        o=r['outputs']['field_with_supplements'];primary=r['outputs']['field_primary_only']
        rank=r['outputs']['native_rank'];original=r['outputs']['original']
        observations['cases_with_primary']+=o['primary_signal'] is not None
        observations['with_association']+=bool(o['association_signals'])
        observations['with_positive_interaction']+=bool(o['interaction_signals'])
        observations['excluded_repulsive_edges']+=o.get('repulsive_interactions_excluded',0)
        observations['supplements_changed_answer']+=o['answer']!=primary['answer']
        observations['different_from_native_rank']+=o['answer']!=rank['answer']
        observations['all_shown_candidates_share_primary']+=bool(o['candidates']) and all(c['primary_present'] for c in o['candidates'])
        observations['improved_over_original']+=o['grade']['pass'] is True and original['grade']['pass'] is not True
        observations['regressed_from_original']+=original['grade']['pass'] is True and o['grade']['pass'] is not True
        observations['improved_over_native_rank']+=o['grade']['pass'] is True and rank['grade']['pass'] is not True
        observations['regressed_from_native_rank']+=rank['grade']['pass'] is True and o['grade']['pass'] is not True
        for key,ok in r['checks'].items():checks[key]+=ok
    report={'status':base['status'],'completed':base['completed'],'expected':base['expected'],
        'error_attempts':base['error_attempts'],'identity_sha256':store.identity_hash,
        'fixed_policy_version':VERSION,'settings':SETTINGS,'metrics':metrics,'observations':observations,
        'checks_passed':checks,'native_call_attempts':read_count(store),'new_llm_calls':0,
        'test_time_tuning':False,'review_count':len(reviews),
        'limitations':['Fresh synthetic development cases, not independent customer data or a public benchmark.',
            'Correct includes allowed abstentions. Review answers are not counted as correct.',
            'Physical preselection still uses coarse fragment-to-line binding and native candidate readout.',
            'Physical forces are reconstructed from exported states, not live query-force telemetry.',
            'Domains and languages are deliberately mixed; inspect strata rather than only totals.']}
    atomic_json(store.root/'varied-results.json',report);atomic_json(store.root/'review-queue.json',reviews)
    lines=['新问题与资料：120 题固定策略本地对比' if base['expected']==120 else '新问题与资料：固定策略本地对比',
        f"状态 {base['status']}，完成 {base['completed']}/{base['expected']}，失败尝试 {base['error_attempts']}",
        '正确数含正确拒答；待审不计为正确。权重、公式与评分器未用测试结果调整。',
        f'本地原生调用尝试 {read_count(store)}，外部 LLM 调用 0。','']
    for arm in ['original','native_rank','field_primary_only','field_with_supplements']:
        lines.append(f"{arm}: {json.dumps(metrics.get('all/'+arm,{}),ensure_ascii=False)}")
    lines.extend(['','分题型正确数：original / native_rank / field_primary_only / field_with_supplements'])
    for kind in KINDS:
        ms=[metrics.get('kind/'+kind+'/'+arm,{}) for arm in ['original','native_rank','field_primary_only','field_with_supplements']]
        lines.append(kind+': '+' / '.join(str(m.get('correct',0))+'/'+str(m.get('cases',0)) for m in ms))
    lines.extend(['',f'观测：{json.dumps(observations,ensure_ascii=False)}',
        f'不变式检查：{json.dumps(checks,ensure_ascii=False)}',f'待审 {len(reviews)} 条，见 review-queue.json。',*report['limitations']])
    (store.root/'结论.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return report


def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--run-dir',type=Path);g.add_argument('--resume',type=Path)
    p.add_argument('--stop-after',type=int);p.add_argument('--count',type=int,default=120)
    p.add_argument('--seed',type=int,default=2026111721);args=p.parse_args()
    if args.stop_after is not None and args.stop_after<1:p.error('--stop-after must be positive')
    cases=generate(args.seed,args.count);root=args.run_dir or args.resume
    config={'engine_exe':str(ROOT.parent/'valhalla-local/engine/valhalla_base.exe'),
        'engine_model':str(ROOT/'data/builds/unified-core-v1'),'engine_port':18979,'head_port':18980,'timeout':60}
    paths=['tests/run_fate_grasp_varied.py','tests/fate_grasp_varied_cases.py','tests/run_validation.py',
        'tests/validation_core.py','valhalla_server/fate_field_grasp.py','valhalla_server/fate_field.py',
        'valhalla_server/fate_approx.py','valhalla_server/hybrid.py','valhalla_server/answer_policy.py']
    identity={'protocol':'varied-field-grasp-v1','policy_version':VERSION,'seed':args.seed,'count':args.count,
        'cases_sha256':digest(cases),'sources':{r:file_hash(ROOT/r) for r in paths},
        'engine_sha256':file_hash(config['engine_exe']),
        'engine_model_files':{str(f.relative_to(config['engine_model'])):file_hash(f)
                              for f in Path(config['engine_model']).rglob('*') if f.is_file()},
        'runtime_config':config,'native_config':CONFIG,'settings':SETTINGS,
        'relevant_environment_sha256':digest({k:v for k,v in os.environ.items() if k.startswith(('VALHALLA_','CUDA_'))}),
        'planned_native_calls':2*len(cases),'hard_native_call_cap':2*len(cases)+12,'new_llm_budget':0}
    store=RunStore(root,identity,[c['id'] for c in cases],resume=bool(args.resume))
    runtime=Runtime(config,root)
    with store.acquire():
        _,done=store.rows();processed=0;store.write_status('RUNNING',completed=len(done))
        atomic_json(root/'cases-with-gold.json',cases)
        for rel in paths:
            dest=root/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():dest.write_bytes((ROOT/rel).read_bytes())
            if file_hash(dest)!=identity['sources'][rel]:raise ValueError('Frozen source mismatch')
        try:
            for case in cases:
                if case['id'] in done:continue
                trace=[];begin=time.monotonic()
                try:
                    if runtime.engine is None:runtime.start_engine()
                    payload={'questions':[],'context':[f['text'] for f in case['facts']],
                        'fate_warmup_only':True,'config':CONFIG}
                    body=infer(runtime,store,payload,case['id'],'warmup');pre=body['session']
                    trace.append({'request':payload,'response':body})
                    payload={'questions':[{'id':case['id'],'text':case['question'],'score_type':'open'}],
                             'session':pre,'context':[],'config':CONFIG}
                    body=infer(runtime,store,payload,case['id'],'question');session=body['session']
                    trace.append({'request':payload,'response':body});row=body['rows'][0];corpus=session['corpus']
                    outputs={'original':resolve_answer(row,corpus,case['question'],'strict'),
                        'field_primary_only':resolve_grasp(row,corpus,session,supplements=False),
                        'field_with_supplements':resolve_grasp(row,corpus,session)}
                    cs=resolve_approx(row,corpus,top_k=10)['candidates']
                    outputs['native_rank']={'answer':cs[0]['text'] if cs else "I don't know."}
                    physical=outputs['field_with_supplements']
                    max_field=max((n['field_strength'] for f in observe(row,session)['fragments']
                                   if f['native_activation']>0 for n in f.get('nodes',[])),default=None)
                    checks={'maximum_field_is_primary':physical['primary_signal'] is None if max_field is None else
                        physical['primary_signal']['field_strength']==max_field,
                        'supplements_preserve_primary':physical['primary_signal']==outputs['field_primary_only']['primary_signal']}
                    if not all(checks.values()):raise AssertionError(str(checks))
                    # Gold stays out of all engine and adapter calls above.
                    for out in outputs.values():out['grade']=grade(case,out['answer'])
                    store.record(case['id'],{'suite':'varied_native','arm':'paired','protocol':'R',
                        'outcome':'COMPARISON','kind':case['kind'],'language':case['language'],'domain':case['domain'],
                        'question':case['question'],'input_facts':case['facts'],'trace':trace,'outputs':outputs,
                        'checks':checks,'seconds':time.monotonic()-begin})
                    processed+=1
                    if processed%10==0 or args.stop_after and processed>=args.stop_after:
                        print(json.dumps({'completed_this_invocation':processed,'completed_total':len(done)+processed,
                            'expected':len(cases),'native_call_attempts':read_count(store)}),flush=True)
                except Exception as exc:
                    store.record(case['id'],{'trace':trace},error=exc);raise
                if args.stop_after and processed>=args.stop_after:break
        finally:
            runtime.close();r=summarize(store)
            print(json.dumps({k:( {n:v for n,v in r['metrics'].items() if n.startswith('all/')} if k=='metrics' else v)
                for k,v in r.items() if k not in {'limitations','settings'}},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
