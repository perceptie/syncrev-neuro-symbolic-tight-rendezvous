"""Locate the first non-identical action and run an independent FP64 diagnostic on failed pairs only."""
import argparse
import hashlib
import json
import os
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from common_v3 import ROOT, atomic, canonical, checkpoint, cell
from run_v3_core_eval import large_options
from syncrev.env import SyncRevEnv
from syncrev.model import batch_obs, SyncRevPolicy
from latency_v3 import acquire, assert_idle
import mission_v3
import stable

RUNS=ROOT/'runs'
NAME='tgsr_mixed'


def pairs():
    out={}
    for f in sorted((RUNS/stable.STAGE).glob('*.json')):
        d=json.loads(f.read_text())
        s=d['stamp']['spec']
        key=(s['train_seed'],s['n'],s['m'],s['k'],s['seed'])
        out.setdefault(key,{})[s['device']]=d['result']['trajectory']
    return {k:v for k,v in out.items() if len(set(v.values()))==2}


@torch.inference_mode()
def replay(key,device,double):
    s,n,m,k,seed=key
    pt=checkpoint(RUNS,NAME,s,'pt')
    spec=dict(pair=list(key),device=device,double=double)
    def do_run():
        logs=[]
        position={}
        orig=SyncRevEnv.get_agent_obs
        def observe(env,i):
            position.update(agent=int(i),time=float(env.t),factual=env._withheld is None)
            return orig(env,i)
        def decision(net,graphs):
            (graph,slots,context),=graphs
            inputs=batch_obs([graph],device)
            ctx=None if context is None else torch.tensor([context],device=device,dtype=torch.float32)
            if double:
                inputs=[v.double() if v.is_floating_point() else v for v in inputs]
                if ctx is not None:
                    ctx=ctx.double()
            scores=net.actor(inputs,public_context=ctx)[:2]
            t,q=(int(x[0].argmax()) for x in scores)
            q=stable.canonical_query(graph,q)[0]
            task=int(slots[t]) if slots is not None else t
            if position['factual']:
                digest=hashlib.sha256()
                for label in sorted(graph):
                    digest.update(np.ascontiguousarray(graph[label]).tobytes())
                if context is not None:
                    digest.update(np.asarray(context,dtype='<f4').tobytes())
                diag=dict(**position,task=task,query=q,input_hash=digest.hexdigest())
                for j,label in enumerate(('task_logits','query_logits')):
                    a=scores[j][0].cpu().numpy()
                    top=np.argsort(-a,kind='stable')[:2]
                    diag[label]=[[int(slots[i]) if slots is not None and j==0 else int(i),float(a[i])] for i in top]
                logs.append(diag)
            return [(task,q)]
        try:
            policy=mission_v3.load_model(pt,device)
            if double:
                policy.double()
            SyncRevEnv.get_agent_obs=observe
            mission_v3.predict_prepared=decision
            row=mission_v3.mission(NAME,seed,large_options(n,m),pt,device,k,'eta')
        finally:
            SyncRevEnv.get_agent_obs=orig
            mission_v3.predict_prepared=stable.ORIGINAL_PREDICT
            mission_v3.load_model.cache_clear()
        return dict(row=row,turns=logs if not double else [])
    return cell(RUNS,'parity_replay',spec,do_run,[pt,Path(__file__).resolve(),stable.SOURCE])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpu')
    args=p.parse_args()
    if args.gpu:
        assert os.environ['CUDA_VISIBLE_DEVICES']==args.gpu
        assert_idle(args.gpu)
    torch.set_num_threads(1)
    results=[]
    failures=pairs()
    print('failed primary pairs to diagnose',len(failures),flush=True)
    with acquire('cuda:0',exclusive=True,blocking=False) if args.gpu else nullcontext():
        for key,expected in failures.items():
            records={}
            for device in ('cpu','cuda:0') if args.gpu else ('cpu',):
                for double in (False,True):
                    if args.gpu:
                        assert_idle(args.gpu)
                    logs=replay(key,device,double)
                    records[device,double]=logs
                    if not double:
                        assert logs['row']['trajectory']==expected[device]
                    print(key,device,double,logs['row']['trajectory'][:12],logs['row']['weighted_throughput'],flush=True)
            if not args.gpu:
                continue
            l,r=(records[device,False]['turns'] for device in ('cpu','cuda:0'))
            idx=next(j for j,(a,b) in enumerate(zip(l,r)) if (a['task'],a['query'])!=(b['task'],b['query']))
            assert l[idx]['input_hash']==r[idx]['input_hash']
            x,y=(records[device,True]['row'] for device in ('cpu','cuda:0'))
            results.append(dict(key=key,first_different_turn_zero_based=idx,cpu=l[idx],gpu=r[idx],
                                fp64_cpu=x,fp64_gpu=y,fp64_match=x['trajectory']==y['trajectory']))
        if args.gpu:
            assert_idle(args.gpu)
            atomic(RUNS/'analysis'/'mismatch_summary.json',results)
            print('FP64 diagnostic matched',sum(r['fp64_match'] for r in results),'of',len(results))


if __name__=='__main__':
    main()
