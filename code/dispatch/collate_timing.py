"""Audit hashes of all fresh device rollouts and materialize inputs for run_v3_analysis."""
from collections import defaultdict
import json
import hashlib
from pathlib import Path
from common_v3 import atomic, canonical, cell, checkpoint, provenance, SEEDS, SCALES, sha
from timed import RUNS, PAIRS, NAME, SOURCE
from stable import STAGE, SOURCE as STABLE
from latency_v3 import summary, model_complexity, load_model

def aggregate(rows):
    timers={'total_ms':'latency_ms','cosy_ms':'cosy_ms','observation_ms':'obs_ms'}
    return dict(hardware=rows[0]['hardware'],hashes=[r['trajectory'] for r in rows],
                symmetric_queries=sum(r['symmetric_queries'] for r in rows),
                canonicalized_queries=sum(r['canonicalized_queries'] for r in rows),
                seeds=[r['seed'] for r in rows],native_calls=sum(r['native_calls'] for r in rows),
                **{label:summary([x for r in rows for x in r[key]]) for label,key in timers.items()},
                per_mission=[dict(seed=r['seed'],native_calls=r['native_calls'],
                                  **{label:summary(r[key]) for label,key in timers.items()}) for r in rows])


def main():
    ref={}
    totals=[]
    pairs=[]
    baseline={}
    for f in (RUNS/'core').glob('*.json'):
        d=json.loads(f.read_text())
        sp=d['stamp']['spec']
        if sp['suite']=='blind_scale' and sp['model']==NAME and sp.get('rank','eta')=='eta':
            n,m=sp['settings']['n_agents'],sp['settings']['n_tasks']
            for r in d['result']:
                ref[sp['train_seed'],n,m,sp.get('k'),r['seed']]=r
    paths=defaultdict(dict)
    for f in (RUNS/STAGE).glob('*.json'):
        d=json.loads(f.read_text())
        sp=d['stamp']['spec']
        key=(sp['train_seed'],sp['n'],sp['m'],sp['k'],sp['seed'])
        assert sp['driver']==SOURCE and sp['model']==NAME and sp['rank']=='eta'
        assert sp['query_tie_break']=='exact_graph_transposition_lowest_id'
        assert d['stamp']['runtime']==provenance()
        assert hashlib.sha256(canonical(d['stamp']).encode()).hexdigest()==f.stem
        assert hashlib.sha256(canonical(d['result']).encode()).hexdigest()==d['sha256']
        assert key not in paths[sp['device']]
        paths[sp['device']][key]=f
    assert set(paths)=={'cpu','cuda:0'} and all(set(v)==set(PAIRS) for v in paths.values())
    matches=[]
    for n,m in SCALES:
        pooled=defaultdict(list)
        for s in SEEDS:
            pt=checkpoint(RUNS,NAME,s,'pt')
            inputs=[pt,Path(__file__).resolve()]
            result={}
            for dev in sorted(paths):
                result[dev]={}
                for label,k in [('Full',None),('Top-K',16)]:
                    rows=[]
                    for key in PAIRS:
                        if key[:4]!=(s,n,m,k):
                            continue
                        f=paths[dev][key]
                        inputs.append(f)
                        d=json.loads(f.read_text())
                        assert d['stamp']['inputs']=={str(pt.resolve()):sha(pt),str(STABLE):sha(STABLE)}
                        row=d['result']
                        assert row['instance']==ref[key]['instance']
                        if dev=='cpu':
                            baseline[key]=row
                        else:
                            cpu=baseline.pop(key)
                            exclude={'trajectory','latency_ms','obs_ms','cosy_ms','native_calls','hardware',
                                     'symmetric_queries','canonicalized_queries'}
                            fields={k:[cpu[k],row[k]] for k in cpu.keys()-exclude if cpu[k]!=row[k]}
                            pairs.append(dict(key=key,cpu=cpu['trajectory'],gpu=row['trajectory'],
                                hash_equal=cpu['trajectory']==row['trajectory'],metrics_equal=not fields,
                                differences=fields,decisions=[len(x['latency_ms']) for x in (cpu,row)]))
                        matches.append(dict(key=key,device=dev,trajectory=row['trajectory'],
                                            core_match=row['trajectory']==ref[key]['trajectory']))
                        rows.append(row)
                    pooled[dev,label].extend(rows)
                    arm=aggregate(rows)
                    if dev!='cpu':
                        base=result['cpu'][label]
                        assert arm['seeds']==base['seeds'],(s,n,m,label)
                        arm['trajectory_matches']=sum(x==y for x,y in zip(arm['hashes'],base['hashes'],strict=True))
                        arm['trajectory_pairs']=len(rows)
                    result[dev][label]=arm
            config=load_model(pt,'cpu').config
            data=dict(full=model_complexity(config,n,m),retained=model_complexity(config,n,16),devices=result)
            spec=dict(suite='latency',model=NAME,train_seed=s,n=n,m=m,k=16,rank='eta',devices=['cuda:0'],
                      missions_full=(1 if n==150 else 5),missions_topk=5,
                      query_tie_break='exact_graph_transposition_lowest_id')
            assert cell(RUNS,'latency',spec,lambda:data,inputs)==data
        for (dev,label),rows in pooled.items():
            totals.append(dict(device=dev,interface=label,n=n,m=m,missions=len(rows),**aggregate(rows)))
    atomic(RUNS/'analysis'/'latency_pooled.json',totals)
    assert len(pairs)==len(PAIRS) and not baseline
    agreed=sum(r['hash_equal'] for r in pairs)
    atomic(RUNS/'analysis'/'trajectory_parity.json',dict(matches=agreed,pairs=len(pairs),
           query_tie_break='exact_graph_transposition_lowest_id',
           passed=agreed==len(pairs),pair_details=pairs,metric_matches=sum(r['metrics_equal'] for r in pairs),
           matching_core=sum(r['core_match'] for r in matches),rows=matches))
    print('CPU/CUDA matches',agreed,len(pairs),'individual devices matching core',sum(r['core_match'] for r in matches))
    assert agreed==len(pairs),f'CPU/CUDA trajectory mismatches: {len(pairs)-agreed}/{len(pairs)}. See trajectory_parity.json.'


if __name__=='__main__':
    main()
