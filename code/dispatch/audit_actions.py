"""Isolate FP32 device-sensitive actions on the same inputs. No changes to mission or timing cells."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from common_v3 import ROOT, atomic, checkpoint, sha
from run_v3_core_eval import large_options
from mission_v3 import mission, load_model
from latency_v3 import acquire, assert_idle
from syncrev.env import SyncRevEnv
from syncrev.model import batch_obs
import torch

RUNS=ROOT/'runs'
OUT=RUNS/'control'/'final'
CACHE=RUNS/'control'/'diagnostic_graphs'
NAME='tgsr_mixed'
FIELDS=('agent_feats','task_feats','agent_agent_edge','agent_task_edge','task_mask','query_mask')
TRAIN=11
SEED=200201
N,M,K=150,500,16


def cpu_trace(path):
    CACHE.mkdir(exist_ok=True)
    model=load_model(path,'cpu')
    events=[]
    original=SyncRevEnv.apply_single_agent
    observe=SyncRevEnv.get_agent_obs
    def obs(env,i):
        nonlocal current
        graph=observe(env,i)
        current=(env,i,graph)
        return graph
    def capture(module,args,kwargs,outputs):
        env,i,graph=current
        if env._withheld is not None:
            return
        tasks,query=[t[0].detach().numpy() for t in outputs[:2]]
        def gap(x):
            if len(x)<=1:
                return 1e9
            a,b=np.partition(x,-2)[-2:]
            return float(b-a)
        a,b=gap(tasks),gap(query)
        if min(a,b)>1.e-4:
            return
        actor_graph={key:v[0].numpy() for key,v in zip(FIELDS,args[0])}
        context=kwargs.get('public_context')
        ctx=context.numpy() if context is not None else np.asarray([])
        from syncrev.sparse import crop_tasks
        _,slots,_=crop_tasks(graph,K,'eta')
        real=np.asarray(slots) if slots is not None else np.arange(len(tasks))
        table=[env.commitment_for(i,int(t)) for t in real]
        idx=len(events)
        f=CACHE/f'graph_{idx:04d}.npz'
        np.savez_compressed(f,**actor_graph,context=ctx,slots=real,assignments=table,t=tasks,q=query)
        events.append(dict(index=idx,turn=turn,time=float(env.t),agent=int(i),task_gap=a,query_gap=b,
                           task=int(real[tasks.argmax()]),commitment=int(table[tasks.argmax()]),
                           query=int(query.argmax()),sha256=sha(f)))
    def apply(env,i,t,q):
        nonlocal turn
        if events and events[-1]['turn']==turn:
            assert events[-1]['task']==t and events[-1]['query']==q
        turn+=1
        return original(env,i,t,q)
    turn=0
    current=None
    handle=model.actor.register_forward_hook(capture,with_kwargs=True)
    try:
        SyncRevEnv.get_agent_obs=obs
        SyncRevEnv.apply_single_agent=apply
        row=mission(NAME,SEED,large_options(N,M),path,'cpu',K,'eta',False)
    finally:
        SyncRevEnv.get_agent_obs=observe
        SyncRevEnv.apply_single_agent=original
        handle.remove()
    assert any(loaded['result']['trajectory']==row['trajectory'] and loaded['stamp']['spec']['device']=='cpu'
               for f in (RUNS/'timing').glob('*.json') for loaded in [json.loads(f.read_text())])
    result=dict(model=NAME,train_seed=TRAIN,mission=SEED,n=N,m=M,k=K,rank='eta',source=sha(Path(__file__)),
                trajectory=row['trajectory'],turns=turn,near_ties=events)
    atomic(OUT/'diagnostic_cpu.json',result)
    print('verified CPU trace',turn,len(events),row['trajectory'])


@torch.inference_mode()
def replay(path,uuid):
    assert uuid==os.environ['CUDA_VISIBLE_DEVICES']
    assert_idle(uuid)
    result=json.loads((OUT/'diagnostic_cpu.json').read_text())
    with acquire('cuda:0',exclusive=True,blocking=False):
        assert_idle(uuid)
        model=load_model(path,'cuda:0')
        rows=[]
        for event in result['near_ties']:
            f=CACHE/("graph_%04d.npz"%event['index'])
            assert sha(f)==event['sha256']
            with np.load(f,allow_pickle=False) as batch:
                ctx=batch['context']
                kw={} if ctx.size==0 else {'public_context':torch.as_tensor(ctx,device='cuda:0')}
                candidate=model.actor(batch_obs({k:batch[k] for k in FIELDS},'cuda:0'),**kw)
                scores=[t[0].cpu().numpy() for t in candidate[:2]]
                slots=batch['slots']
                assignments=batch['assignments']
                choice=[int(v.argmax()) for v in scores]
                for j,label in enumerate(('t','q')):
                    a,b=int(batch[label].argmax()),choice[j]
                    if a==b:
                        continue
                    rows.append(dict(turn=event['turn'],time=event['time'],agent=event['agent'],head=label,
                                     cpu_action=int(slots[a]) if j==0 else a,gpu_action=int(slots[b]) if j==0 else b,
                                     cpu_commitment=int(assignments[a]) if j==0 else None,
                                     gpu_commitment=int(assignments[b]) if j==0 else None,
                                     cpu_logits=[float(batch[label][i]) for i in (a,b)],
                                     gpu_logits=[float(scores[j][i]) for i in (a,b)]))
        assert_idle(uuid)
    atomic(OUT/'diagnostic_gpu.json',dict(device=uuid,inputs=len(result['near_ties']),argmax_differences=rows))
    print('diagnostic differences',len(rows),rows[:4])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu')
    args=parser.parse_args()
    torch.set_num_threads(1)
    pt=checkpoint(RUNS,NAME,TRAIN,'pt')
    if args.gpu:
        replay(pt,args.gpu)
    else:
        cpu_trace(pt)
