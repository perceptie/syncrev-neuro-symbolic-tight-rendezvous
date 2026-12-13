"""Read-only comparison of the original FP32 pilot, including the failed pair audit."""
from collections import defaultdict
import hashlib
import json
import numpy as np
from common_v3 import sha, canonical, atomic, provenance
from timed import RUNS, SOURCE, NAME
from stable import canonical_query

control=RUNS/'control'/'final'
cache=RUNS/'control'/'diagnostic_graphs'
rows=defaultdict(dict)
for f in sorted((RUNS/'timing').glob('*.json')):
    d=json.loads(f.read_text())
    stamp=d['stamp']
    sp=stamp['spec']
    assert sp['model']==NAME and sp['driver']==SOURCE
    assert stamp['runtime']==provenance()
    assert hashlib.sha256(canonical(d['result']).encode()).hexdigest()==d['sha256']
    assert hashlib.sha256(canonical(stamp).encode()).hexdigest()==f.stem
    for path,h in stamp['inputs'].items():
        assert sha(path)==h
    key=sp['train_seed'],sp['n'],sp['m'],sp['k'],sp['seed']
    rows[sp['device']][key]=d['result']
assert set(rows['cuda:0'])<=set(rows['cpu'])
pairs=[]
for key,gpu in rows['cuda:0'].items():
    cpu=rows['cpu'][key]
    exclude={'trajectory','latency_ms','cosy_ms','native_calls','obs_ms','hardware'}
    diff={m:[cpu[m],gpu[m]] for m in cpu.keys()-exclude if cpu[m]!=gpu[m]}
    pairs.append(dict(key=key,cpu=cpu['trajectory'],gpu=gpu['trajectory'],
                      match=cpu['trajectory']==gpu['trajectory'],metric_differences=diff))
cpu= json.loads((control/'diagnostic_cpu.json').read_text())
gpu= json.loads((control/'diagnostic_gpu.json').read_text())
details=[]
for event in gpu['argmax_differences']:
    src=next(e for e in cpu['near_ties'] if e['turn']==event['turn'])
    f=cache/("graph_%04d.npz"%src['index'])
    assert sha(f)==src['sha256']
    with np.load(f,allow_pickle=False) as data:
        graph=dict(data)
    assert event['head']=='q'
    i,j=event['cpu_action']-1,event['gpu_action']-1
    p=np.arange(len(graph['agent_feats']))
    p[[i,j]]=p[[j,i]]
    for name in ('agent_feats','agent_task_edge'):
        assert np.array_equal(graph[name],graph[name][p])
    aa=graph['agent_agent_edge']
    assert np.array_equal(aa,aa[p][:,p])
    assert np.array_equal(graph['query_mask'][1:],graph['query_mask'][1:][p])
    a,b=canonical_query(graph,i+1),canonical_query(graph,j+1)
    assert a==b and a[1]
    # Negative controls break the transposition in one input at a time.
    for field,index in [('agent_feats',(i,0)),('agent_task_edge',(i,0,0)),('agent_agent_edge',(i,j,0))]:
        alt=graph.copy()
        alt[field]=alt[field].copy()
        alt[field][index]+=1.
        assert canonical_query(alt,i+1)[0]!=canonical_query(alt,j+1)[0]
    details.append(dict(**event,canonical_query=a[0],exact_transposition=True,negative_controls=3))
summary=dict(cpu=len(rows['cpu']),gpu=len(rows['cuda:0']),pairs=len(pairs),matched=sum(p['match'] for p in pairs),
             metric_matches=sum(not p['metric_differences'] for p in pairs),details=pairs,diagnostic=details)
atomic(RUNS/'analysis'/'pilot_summary.json',summary)
print({k:v for k,v in summary.items() if isinstance(v,int)},'diagnostic differences',len(details))
