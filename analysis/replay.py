"""Compare output-only filtering and re-encoding at the same initial decision states.

Build first with make -C code native. Use a single BLAS thread. No training, trajectories
or Torch required. Rows use original graph slots including the zero token.
"""
from pathlib import Path
import argparse, csv, gzip, io, json, sys
import numpy as np
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[1]
RANKS=('eta','cosy_rate')
MODELS=('tgsr_mixed_strict','tgsr_mixed','tgsr_strict_h')


def compare(z,mask,slots,znew,masknew):
    selected=slots[masknew]
    assert len(selected) and mask[selected].all()
    original=int(z.argmax())
    assert mask[original]
    reference=z[selected].astype(float)
    scores=znew[masknew].astype(float)
    restricted=int(selected[reference.argmax()])
    action=int(selected[scores.argmax()])
    assert action==int(slots[znew.argmax()])
    kept=original in selected
    assert kept==(original==restricted)
    logp=reference-logsumexp(z[mask].astype(float))
    logq=scores-logsumexp(scores)
    trunc=-logsumexp(logp)
    conditional=logp+trunc
    shift=np.dot(np.exp(logq),logq-conditional)
    total=np.dot(np.exp(logq),logq-logp)
    assert min(trunc,shift,total)>-1e-10 and abs(total-trunc-shift)<1e-10
    return (original, restricted, action, int(kept), max(0.,trunc), max(0.,shift), max(0.,total)), (selected,logp,logq)


def run(root,code,first):
    sys.path[:0]=[str(code),str(code/'experiments')]
    from common_v3 import env_flags, SCALES, SEEDS
    from syncrev.env import SyncRevEnv
    from syncrev.eval_suite import instance_digest

    class ArchiveUniform:
        # Array multiply then add, with two separate FP64 roundings. Native
        # Generator.uniform can round differently between CPU builds.
        def __init__(self,rng):
            self.rng=rng
        def __getattr__(self,name):
            return getattr(self.rng,name)
        def uniform(self,low,high,size):
            return self.rng.random(size)*(high-low)+low

    class InitialLedger(SyncRevEnv):
        def _instance(self):
            rng=self.rng
            try:
                self.rng=ArchiveUniform(rng)
                return super()._instance()
            finally:
                self.rng=rng

    with gzip.open(Path(__file__).with_name('instance_keys.csv.gz'),'rt') as f:
        keys={(int(r['N']),int(r['M']),int(r['mission'])):r['digest'] for r in csv.DictReader(f) if r['suite']=='blind_scale'}
    assert len(keys)==130
    from syncrev.numpy_policy import NumpySyncRevActor
    from syncrev.sparse import crop_tasks
    actors={(m,t):NumpySyncRevActor(root/'models'/m/str(t)/'best_actor.npz',dtype=np.float64)
            for m in MODELS for t in SEEDS}
    probes=json.loads((root/'data/analysis/probe_summary.json').read_bytes())
    old={(p['spec']['model'],p['spec']['train_seed'],r['scale'][0],r['agent'],r['interface']):r
         for p in probes for r in p['result'] if r['layer']==1}
    predictions={}
    def record(key,val):
        if key in predictions: assert predictions[key]==val
        predictions[key]=val
    buf=io.StringIO()
    out=csv.writer(buf,lineterminator='\n')
    out.writerow('N M mission agent policy train rank eligible cropped full restricted new kept trunc shift total'.split())
    count=0
    ntotal=(5 if first else 130)*8*len(actors)*len(RANKS)
    slot=np.full((ntotal,17),-1,np.int16)
    lp=np.full((ntotal,17),-np.inf)
    lq=lp.copy()
    for n,m in SCALES:
        draws=1 if first else (20 if n>=100 else 30)
        for mission in range(200201,200201+draws):
            for model in MODELS:
                env=InitialLedger(n,m,mode='horizon',layout='multi_room',seed=mission,
                               query_budget=max(8,round(2*n/3)),**env_flags(model))
                assert instance_digest(env)==keys[n,m,mission],(n,m,mission,model)
                turns=env.begin_epoch()[:8]
                assert len(turns)==8
                for a in turns:
                    obs=env.get_agent_obs(a)
                    task=obs['task_mask']
                    legal=int(task[1:].sum())
                    inputs=[crop_tasks(obs,16,rank) for rank in RANKS]
                    for train in SEEDS:
                        actor=actors[model,train]
                        z=actor.logits(obs)[0]
                        for rank,(graph,indices,ctx) in zip(RANKS,inputs):
                            crop=indices is not None
                            assert crop==(legal>16)
                            if crop:
                                assert len(indices)==17 and indices[0]==0
                                new=actor.logits(graph,ctx)[0]
                            else:
                                assert graph is obs
                                indices=np.arange(len(task))
                                new=z
                            row,(ids,original_logp,short_logq)=compare(z,task,indices,new,graph['task_mask'])
                            j=len(ids)
                            slot[count,:j]=ids
                            lp[count,:j]=original_logp
                            lq[count,:j]=short_logq
                            if mission==200201:
                                key=(model,train,n,int(a))
                                record((*key,'Full'),row[0])
                                record((*key,'Top-K ('+rank+')'),row[2])
                            out.writerow([n,m,mission,a,model,train,rank,legal,int(crop),*row])
                            count+=1
        print('completed',n,m,draws,'cumulative pairs',count,flush=True)
    print('initial instance digests matched',5 if first else 130,'across',len(MODELS),'policies')
    assert predictions.keys()==old.keys(),(len(predictions),len(old))
    mismatch=[(k,v,old[k]['selected_action']) for k,v in predictions.items() if v!=old[k]['selected_action']]
    print('archived FP32 vs replay FP64 slots',len(old),'disagreements',len(mismatch),mismatch[:6])
    assert count==(5 if first else 130)*8*15*2
    return buf.getvalue().encode(),dict(slot=slot,full_logp=lp,short_logq=lq)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--code',type=Path)
    p.add_argument('--first',action='store_true',help='Reconcile only the archived initial ledger per scale')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    result,scores=run(args.root,args.code or args.root/'code',args.first)
    np.savez_compressed(args.out.with_suffix('').with_suffix('.npz'),**scores)
    args.out.write_bytes(gzip.compress(result,mtime=0))
