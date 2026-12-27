"""Run the standard V3 analysis with a worker pool for independent paired contrasts."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import time
import numpy as np
from common_v3 import ROOT, atomic, canonical, sha, provenance, env_flags
import run_v3_analysis as analysis

RUNS=ROOT/'runs'
OUT=RUNS/'analysis'
CONTROL=RUNS/'control'/'final'
DEFAULT_PAIRED=analysis.paired
DEFAULT_CURVES=analysis.training_curves
QUEUE=[]
GROUP_IGNORE=('model','train_seed','protocol','push_seed','first','count','device','k','rank')


def training(root):
    runs=DEFAULT_CURVES(root)
    prior=json.loads((OUT/'training_block_summary.json').read_text())
    index={(entry['model'],entry['seed']):entry['blocks'] for entry in prior}
    assert len(index)==len(runs)==107
    keys=('step','training_mode','complete_ready_stay_rate','reserve_choices','weighted_throughput',
          'makespan','mean_return','idle_pct','awt','success_rate','policy_loss','value_loss',
          'approx_joint_kl','completed_episodes_this_update')
    for entry in runs:
        path=root/'train'/entry['model']/str(entry['seed'])/'train_log.jsonl'
        records=[json.loads(line) for line in path.read_text().splitlines()]
        steps=[{k:r[k] for k in keys if k in r} for r in records if r['step']>0]
        assert [r['step'] for r in steps]==list(range(1,241))
        for row in steps:
            rc=row['reserve_choices']
            if rc['available_turns']:
                assert abs(row['complete_ready_stay_rate']-rc['available_stay']/rc['available_turns'])<1e-12
        entry['per_update']=steps
        for block in index[entry['model'],entry['seed']]:
            items=[r for r in steps if block['first_update']<=r['step']<=block['last_update']
                   and r['training_mode']==block['mode']]
            assert len(items)==block['updates']
            for key in ('turns','stay'):
                assert sum(r['reserve_choices']['available_'+key] for r in items)==block['ready_'+key]
        assert all(v['argmax_flips']==0 for v in entry['exports'].values())
    return runs


@lru_cache(None)
def digest(path):
    return sha(path)


def verify(stage):
    runtime=provenance()
    docs=Counter()
    signatures=set()
    logical=set()
    instances={}
    for f in (RUNS/stage).glob('*.json'):
        d=json.loads(f.read_text())
        stamp=d['stamp']
        assert hashlib.sha256(canonical(stamp).encode()).hexdigest()==f.stem,f
        assert hashlib.sha256(canonical(d['result']).encode()).hexdigest()==d['sha256'],f
        assert stamp['runtime']==runtime,f
        for path,expected in stamp['inputs'].items():
            assert digest(path)==expected,path
        spec=stamp['spec']
        key=canonical(spec)
        assert key not in signatures
        signatures.add(key)
        docs[spec['suite']]+=1
        if stage in ('latency','probe'):
            continue
        rows=d['result']
        assert [r['seed'] for r in rows]==list(range(spec['first'],spec['first']+spec['count']))
        for row in rows:
            r=row.get('reference',row)
            if stage in ('comm','pybullet'):
                assert r['team_gate']==env_flags(spec['model']).get('team_gate')
            if stage=='comm':
                assert r['oracle_reference']==(spec['protocol']=='oracle')
                assert r['eta_source']=='public_geometry_and_prior' and r['eta_count']>0
                assert r['sent']<=r['B']
                if spec['suite']=='deletion':
                    assert row['noop_exact'] and len(row['interventions'])==len(r['receipts'])
                    for case in row['interventions']:
                        assert case['pre']==r['pre'][str(case['mid'])]
            if stage=='pybullet':
                assert r['torch_loaded'] is False and r['hz']==60 and r['pybullet']=='3.2.7'
                assert 0<r['physics_ticks']<=60*(120 if spec['mode']=='horizon' else 360)
            if 'instance' in r:
                context=(canonical(spec.get('settings',{})),r['seed'])
                value=r['instance'],r.get('schedule')
                assert instances.setdefault(context,value)==value,(stage,context,spec)
    if stage in ('comm','pybullet'):
        groups=json.loads((CONTROL/(stage+'_plan.json')).read_text())
        logical={canonical(sp) for group in groups for sp in group}
        assert logical==signatures
    print(stage,docs,flush=True)
    return dict(cells=len(signatures),suites=dict(docs),matched_instances=len(instances))


def make_job(left,right,lattice):
    i=len(QUEUE)
    QUEUE.append((left,right,lattice))
    return dict(job=i)


def compute(i):
    return DEFAULT_PAIRED(*QUEUE[i])


def flush(path,obj):
    if path.name in ('statistics.json','sweep_summary.json'):
        print(time.strftime('%F %T'),'paired jobs',len(QUEUE),flush=True)
        # Cache the exact same deterministic multinomial count matrices before fork.
        for n in sorted({len(a) for a,b,_ in QUEUE}):
            analysis.resample_counts(n)
        with get_context('fork').Pool(WORKERS) as pool:
            for i,result in enumerate(pool.imap(compute,range(len(QUEUE)),chunksize=32)):
                record=obj['paired'][i]
                assert record.pop('job')==i
                record.update(result)
                if i and i%20000==0:
                    print(time.strftime('%F %T'),i,'paired jobs',flush=True)
        assert len(obj['paired'])==len(QUEUE)
        QUEUE.clear()
    atomic(path,obj)


def rates():
    # Report fractions only when the opportunity / budget exists.
    groups=defaultdict(lambda:defaultdict(list))
    points=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    reference={'budget':8,'p_silent':.3,'severity_noise':0.,'packet_loss':0.,'loss':0.,'payload':'full'}
    for stage in ('core','comm','pybullet'):
        for f in sorted((RUNS/stage).glob('*.json')):
            d=json.loads(f.read_text())
            sp=d['stamp']['spec']
            if sp['suite']=='deletion':
                continue
            group=canonical([stage,{k:v for k,v in sp.items() if k not in GROUP_IGNORE}])
            arm=canonical([sp['model'],sp.get('protocol'),sp.get('k'),sp.get('rank')])
            mode=sp.get('mode',sp.get('settings',{}).get('mode','makespan'))
            for row in d['result']:
                r={**row,**row.get('metrics',{})}
                cap=r.get('B',sp.get('settings',{}).get('query_budget',0 if sp.get('protocol')=='passive' else 8))
                sent=r['sent'] if stage=='comm' else len(row['messages']) if 'messages' in row else r['queries_used']
                rc=r['reserve_choices']
                assert 0<=sent<=cap
                def put(key,value):
                    groups[group,arm,key][row['seed']].append((sp['train_seed'],sp.get('push_seed'),value))
                put('ready',rc['available_turns'])
                put('stay',rc['available_stay'])
                if cap:
                    put('exhaustion_pct',100*int(sent==cap))
                if mode=='makespan':
                    put('return_pct',100*int(r['success']))
                if 'home' in r:
                    put('home_agent_pct',100*r['home']/(12 if stage=='comm' else 10))
                if 'lost' in r:
                    put('lost_packets',len(r['lost']))
                if 'messages' in r:
                    put('lost_packets',sum(bool(m.get('lost',False)) for m in r['messages']))
                if stage=='comm' and sp['suite'] in ('budget','silence','payload','severity','loss'):
                    key=next(k for k in reference if k in sp)
                    for measure in ('time','collisions','tasks','success','sent'):
                        points[stage,mode,sp['model'],sp['protocol'],key,measure][sp[key]][row['seed']].append(r[measure])
                if stage=='pybullet' and sp['suite']=='shared' and sp['model']=='tgsr_mixed' and sp['protocol'] in ('severe','generic'):
                    for key,other in [('severity_noise','loss'),('loss','severity_noise')]:
                        if sp[other]==0.:
                            for measure in ('weighted_throughput','makespan','collisions','success'):
                                points[stage,mode,sp['model'],sp['protocol'],key,measure][sp[key]][row['seed']].append(r[measure])
    results=[]
    for (group,arm,key),missions in groups.items():
        if key=='stay':
            continue
        seeds,push=defaultdict(list),defaultdict(list)
        vals=[]
        def ratio(t,s):
            return 100*sum(s)/sum(t) if sum(t)>0 else None
        def pool(pairs):
            if key=='ready':
                t,s=zip(*pairs)
                return ratio(t,s)
            return float(np.mean([x for x,y in pairs]))
        all_pairs=[]
        for mid,reps in missions.items():
            pairs=[]
            for idx,(s,ps,v) in enumerate(reps):
                stay=groups[group,arm,'stay'][mid][idx][2] if key=='ready' else None
                pairs.append((v,stay))
                if s is not None:
                    seeds[s].append((v,stay))
                if ps is not None:
                    push[ps].append((v,stay))
            all_pairs.extend(pairs)
            val=pool(pairs)
            if val is not None:
                vals.append(val)
        def by_seed(which):
            values=[v for p in which.values() if (v:=pool(p)) is not None]
            return analysis.summary(values) if values else None
        results.append(dict(group=group,arm=arm,metric='complete_ready_stay_pct' if key=='ready' else key,
                            pooled=pool(all_pairs),mission=analysis.summary(vals) if vals else None,
                            cross_seed=by_seed(seeds),cross_push_seed=by_seed(push),
                            **(dict(ready_turns=sum(v for v,s in all_pairs),ready_stay=sum(s for v,s in all_pairs))
                               if key=='ready' else {})))
    atomic(OUT/'derived_summary.json',results)
    rows=[]
    for (stage,mode,model,protocol,key,measure),grid in sorted(points.items()):
        base=reference[key]
        for value,group in sorted(grid.items()):
            if value!=base:
                rows.append(dict(stage=stage,mode=mode,model=model,protocol=protocol,variable=key,
                                 metric=measure,value=value,reference=base,
                                 **make_job(group,grid[base],measure=='weighted_throughput')))
    flush(OUT/'sweep_summary.json',{'paired':rows})


def main():
    global WORKERS
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=64)
    parser.add_argument('--check',nargs='+')
    args=parser.parse_args()
    WORKERS=args.workers
    assert 1<=WORKERS<=72 and __debug__
    if args.check:
        for name in args.check:
            if name=='training':
                print('training',len(training(RUNS)))
            else:
                verify(name)
        return
    recorded=json.loads((RUNS/'control'/'core_stop_sha256.json').read_text())
    for file,expected in recorded.items():
        assert digest(RUNS/file)==expected,file
    results={stage:verify(stage) for stage in ('core','comm','pybullet','probe','latency')}
    assert [r['cells'] for r in results.values()]==[1365,12150,1880,75,25]
    assert len(json.loads((RUNS/'complexity.json').read_text()))==135
    atomic(OUT/'coverage_summary.json',results)
    rates()
    analysis.training_curves=training
    analysis.paired=make_job
    analysis.atomic=flush
    analysis.analyze(RUNS)
    print(time.strftime('%F %T'),'complete')


if __name__=='__main__':
    main()
