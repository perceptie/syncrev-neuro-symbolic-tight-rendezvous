"""Multi-model probe and exact model complexity. CPU only, preserving the locked V3 cell schema."""
import argparse
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import json
import time
from common_v3 import MODELS, ROOT, SEEDS, SCALES, atomic, checkpoint, cell, provenance
from run_v3_core_eval import SPARSE_MODELS
from mission_v3 import load_model

RUNS=ROOT/'runs'


def collect(job):
    from attention_probe_v3 import mission_probe
    name,s,(n,m)=job
    path=checkpoint(RUNS,name,s,'pt')
    spec=dict(suite='probe',model=name,train_seed=s,n=n,m=m,k=16,rank='eta')
    rows=cell(RUNS,'probe',spec,
              lambda:mission_probe(load_model(path,'cpu'),name,n,m,200201,16),[path,Path(__file__)])
    assert {r['interface'] for r in rows}=={'Full','Top-K (eta)','Top-K (cosy_rate)'}
    assert len(rows)==8*3*2 and all(r['mission']==200201 for r in rows)
    return len(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=64,choices=range(1,73),metavar='N')
    args=parser.parse_args()
    import torch
    from syncrev.model import model_complexity
    torch.set_num_threads(1)
    choice=json.loads((RUNS/'selected_sparse.json').read_text())
    assert choice['runtime']==provenance()
    assert (choice['winner']['rank'],choice['winner']['k'])==('eta',16)
    jobs=list(product(SPARSE_MODELS,SEEDS,SCALES))
    print(time.strftime('%F %T'),len(jobs),'jobs')
    with get_context('fork').Pool(args.workers) as pool:
        print('probe rows',sum(pool.imap_unordered(collect,jobs)))
    table=[]
    for name in MODELS:
        model=load_model(checkpoint(RUNS,name,SEEDS[0],'pt'),'cpu')
        for n,m in SCALES:
            row=model_complexity(model.config,n,m)
            for role in ('actor','critic'):
                assert row[role+'_parameters']==sum(p.numel() for p in getattr(model,role).parameters() if p.requires_grad)
            table.append(dict(model=name,n=n,m=m,**row))
    assert len(table)==135
    atomic(RUNS/'complexity.json',table)
    print(time.strftime('%F %T'),len(table),'complexity entries')
