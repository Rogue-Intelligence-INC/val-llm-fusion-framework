"""Small fixed-formula paired test; native-only, immutable identity, resumable.

New: --run-dir PATH [--stop-after N]
Resume: --resume PATH
Gold is used only after all policies have resolved the same native response.
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
from validation_core import RunStore, atomic_json, file_hash, digest, grade, is_abstention
from validation_cases import generate
from run_validation import Runtime, CONFIG
from valhalla_server.answer_policy import resolve_answer
from valhalla_server.fate_approx import resolve_approx
from valhalla_server.fate_field import observe, resolve_field, SETTINGS, VERSION


def comparison(row,session):
    corpus=session.get('corpus') or []
    observation=observe(row,session)
    outputs={'original':resolve_answer(row,corpus,'','strict'),
             'internal_field':resolve_field(row,corpus,session,observation=observation),
             'without_interaction':resolve_field(row,corpus,session,observation=observation,interaction=False)}
    cs=resolve_approx(row,corpus,top_k=10)['candidates']
    outputs['native_rank']={'answer':cs[0]['text'] if cs else "I don't know."}
    return observation,outputs


def summarize(store, engine_calls):
    base=store.summarize();groups={}; obs_totals={};paired={}
    _,done=store.rows()
    for item_id in done:
        r=json.loads(store._path(item_id).read_text(encoding='utf-8'))['result']
        scope=r['suite'];obs=obs_totals.setdefault(scope,Counter())
        fs=r['observation']['fragments']
        obs['cases']+=1;obs['fragments']+=len(fs)
        obs['ready_fragments']+=sum(f['ready'] for f in fs)
        obs['cases_with_ready_fragment']+=any(f['ready'] for f in fs)
        obs['positive_pairs']+=sum(f.get('positive_pair_count',0) for f in fs)
        obs['negative_pairs']+=sum(f.get('negative_pair_count',0) for f in fs)
        obs['duplicate_states_removed']+=sum(f.get('duplicate_states_removed',0) for f in fs)
        obs['duplicate_signal_instances_removed']+=sum(f.get('duplicate_signal_instances_removed',0) for f in fs)
        obs['birth_neutral_root_fragments']+=sum(abs(f.get('neutral_root',-99)-1)<1e-9 for f in fs)
        for f in fs:
            for branch in f['branches']:obs['branch/'+branch]+=1
        for name,out in r['outputs'].items():
            key=scope+'/'+name;m=groups.setdefault(key,Counter());g=out['grade']
            m['cases']+=1;m['answered']+=not g['abstained'];m['correct']+=g['pass'] is True
            m['correct_answers']+=g['pass'] is True and not g['abstained']
            m['correct_abstentions']+=g['pass'] is True and g['abstained']
            m['wrong_answers']+=g['pass'] is False and not g['abstained']
            m['review_answers']+=g['pass'] is None and not g['abstained']
            m['abstained']+=g['abstained']
        a,b=r['outputs']['original'],r['outputs']['internal_field']
        p=paired.setdefault(scope,Counter())
        p['changed_answers']+=a['answer']!=b['answer']
        p['improved']+=a['grade']['pass'] is not True and b['grade']['pass'] is True
        p['regressed']+=a['grade']['pass'] is True and b['grade']['pass'] is not True
        p['same_correctness']+=(a['grade']['pass'] is True)==(b['grade']['pass'] is True)
    calls=sum(2 for i in done if i.startswith('fresh-'))
    report={'status':base['status'],'expected':base['expected'],'completed':base['completed'],
            'pending_count':len(base['pending']),'error_attempts':base['error_attempts'],
            'identity_sha256':store.identity_hash,'metrics':groups,'observations':obs_totals,'paired':paired,
            'new_engine_calls_total_committed':calls,'new_engine_calls_this_invocation':engine_calls,
            'new_llm_calls':0,'formula_fitted_on_test':False,'settings':SETTINGS,
            'limitations':['Shared synthetic templates, not an independent benchmark.',
                'Forces reconstructed from exported states, not live query-time force telemetry.',
                'Fragment activation is query-conditioned; cell geometry is stored material state.',
                'No line-level cell attribution; formula cannot prove that a cited line answers a question.',
                'Strong fields and links are not calibrated truth or entanglement measurements.',
                'Top 32 distinct physical states per fragment; induced subgraph only.',
                'Paired policies share native engine outputs; this does not test long-run policy feedback.']}
    atomic_json(store.root/'field-results.json',report)
    lines=['内部引力与交互：固定公式小规模配对测试',f"状态：{base['status']}，完成 {base['completed']}/{base['expected']}",
           '未使用文本七信号、LLM、测试答案拟合或阈值搜索。',
           '物理观测：从导出的片段状态重建；不是实时受力追踪。',
           'Fij=(signature_similarity-native_root)*field_i*field_j/(distance_squared+0.1)',
           'H=(min(g1,g2)+mean(g)+attraction_share-repulsion_share)/3',
           'rank=native_score/native_max+0.25*H*fragment_activation/max_activation',
           'g=field_strength/max_field；两个强场、多个高于均值的场、吸引占优交互三路择一；节点至少两个，候选分离达到原生 alg_delta_rel 时回答。',
           'without_interaction：移除交互支持与吸引占优条件，保留原生候选排序和分离条件。','']
    for key,m in groups.items():lines.append(f"{key}: {json.dumps(m,ensure_ascii=False)}")
    lines.extend(['',f"观测：{json.dumps(obs_totals,ensure_ascii=False)}",f"配对变化：{json.dumps(paired,ensure_ascii=False)}",
                  f'本批已提交新引擎调用 {calls}，新 LLM 调用 0。',*report['limitations']])
    (store.root/'结论.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return report


def main():
    p=argparse.ArgumentParser();group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--run-dir',type=Path);group.add_argument('--resume',type=Path)
    p.add_argument('--stop-after',type=int)
    p.add_argument('--seed',type=int,default=2026111710)
    p.add_argument('--replay-start',type=int,default=100)
    args=p.parse_args();root=args.run_dir or args.resume
    if args.stop_after is not None and args.stop_after<1:p.error('--stop-after must be positive')
    if not 80<=args.replay_start<=280:p.error('--replay-start must be 80..280')
    source=ROOT/'tests/validation_runs/full_20261117_v4'
    dataset=json.loads((source/'dataset-with-gold.json').read_text(encoding='utf-8'))
    replay=[c for c in dataset if c['suite']=='synthetic_holdout'][args.replay_start:args.replay_start+20]
    fresh=generate(seed=args.seed,blind_count=10,mechanism_count=0,fillers=8)
    for i,c in enumerate(fresh):c['id']=f'fresh-{i:02d}';c['suite']='fresh_native'
    tasks=[(c['id'],c,None) for c in fresh];sources={}
    for c in replay:
        path=source/'items'/(hashlib.sha256((c['id']+'::fate::R').encode()).hexdigest()+'.json')
        tasks.append((c['id'],c,path));sources[c['id']]=file_hash(path)
    runtime_config={'engine_exe':str(ROOT.parent/'valhalla-local/engine/valhalla_base.exe'),
        'engine_model':str(ROOT/'data/builds/unified-core-v1'),'engine_port':18979,'head_port':18980,'timeout':60}
    paths=['valhalla_server/fate_field.py','valhalla_server/answer_policy.py','valhalla_server/fate_approx.py',
           'valhalla_server/hybrid.py','tests/validation_core.py','tests/validation_cases.py',
           'tests/run_validation.py','tests/run_fate_field_validation.py']
    identity={'protocol':VERSION+'-paired','seed':args.seed,'replay_start':args.replay_start,
              'source_hashes':{s:file_hash(ROOT/s) for s in paths},
              'saved_artifacts':sources,'dataset_sha256':file_hash(source/'dataset-with-gold.json'),
              'cases':digest([c for _,c,_ in tasks]),'engine_sha256':file_hash(runtime_config['engine_exe']),
              'model_files':{str(f.relative_to(runtime_config['engine_model'])):file_hash(f)
                             for f in Path(runtime_config['engine_model']).rglob('*') if f.is_file()},
              'config':runtime_config,'engine_config':CONFIG,'settings':SETTINGS,
              'new_engine_budget':20,'new_llm_budget':0}
    store=RunStore(root,identity,[i for i,_,_ in tasks],resume=bool(args.resume))
    runtime=Runtime(runtime_config,root);calls=0;processed=0
    with store.acquire():
        _,done=store.rows()
        store.write_status('RUNNING',completed=len(done))
        atomic_json(root/'cases-with-gold.json',[c for _,c,_ in tasks])
        frozen=root/'source_snapshot';frozen.mkdir(exist_ok=True)
        for rel in paths:
            dst=frozen/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():dst.write_bytes((ROOT/rel).read_bytes())
            if file_hash(dst)!=identity['source_hashes'][rel]:raise ValueError('Frozen source mismatch')
        try:
            for item_id,case,saved in tasks:
                if item_id in done:continue
                begin=time.monotonic();trace=[]
                try:
                    if saved:
                        old=json.loads(saved.read_text(encoding='utf-8'))['result']
                        row=old['native_output'];session=old['trace'][-1]['response']['session']
                        pre=old['trace'][0]['response'].get('session') or {}
                        scope='saved_replay';trace=[{'saved_artifact':str(saved),'sha256':sources[item_id]}]
                    else:
                        if runtime.engine is None:runtime.start_engine()
                        request={'questions':[],'context':[f['text'] for f in case['facts']],
                                 'fate_warmup_only':True,'config':CONFIG}
                        calls+=1;body=runtime.infer(request);pre=body['session']
                        trace.append({'request':request,'response':body})
                        request={'questions':[{'id':item_id,'text':case['question'],'score_type':'open'}],
                                 'session':pre,'context':[],'config':CONFIG}
                        calls+=1;body=runtime.infer(request);session=body['session'];row=body['rows'][0]
                        trace.append({'request':request,'response':body});scope='fresh_native'
                    observation,outputs=comparison(row,session)
                    pre_observation=observe(row,pre)
                    # Only here may gold be consulted.
                    for out in outputs.values():out['grade']=grade(case,out['answer'])
                    result={'suite':scope,'arm':'paired','protocol':'R','outcome':'COMPARISON',
                            'seconds':time.monotonic()-begin,'case_id':item_id,'kind':case['kind'],
                            'question':case['question'],'input_facts':case['facts'],'trace':trace,
                            'native_row':row,'observation':observation,'pre_question_observation':pre_observation,
                            'outputs':outputs}
                    store.record(item_id,result)
                    processed+=1
                    print(json.dumps({'id':item_id,'completed_this_invocation':processed,
                        'ready_fragments':sum(f['ready'] for f in observation['fragments']),
                        'original':outputs['original']['grade']['pass'],
                        'internal_field':outputs['internal_field']['grade']['pass']}),flush=True)
                except Exception as exc:
                    store.record(item_id,{'trace':trace},error=exc)
                    raise
                if args.stop_after and processed>=args.stop_after:break
        finally:
            runtime.close()
            report=summarize(store,calls)
            print(json.dumps({k:v for k,v in report.items() if k not in {'limitations','settings'}},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
