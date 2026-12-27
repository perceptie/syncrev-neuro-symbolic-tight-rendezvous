"""Deterministic tie-break for an exact symmetry of the observable graph.

No score threshold: a transposition must leave every actor input unchanged.
Only the query token can be relabelled. This is a separate timing protocol.
"""
import argparse
from pathlib import Path
import numpy as np
import timed
import mission_v3

SOURCE=Path(__file__).resolve()
STAGE='timing_symmetric'
ORIGINAL_PREDICT=mission_v3.predict_prepared
ORIGINAL_CELL=timed.cell
COUNTS={}


def canonical_query(graph,q):
    if not q:
        return q,False
    a=graph['agent_feats']
    i=q-1
    assert graph['query_mask'][q]
    same=np.all(a==a[i],axis=1) & graph['query_mask'][1:]
    same[i]=False
    for j in np.flatnonzero(same):
        if not np.array_equal(graph['agent_task_edge'][i],graph['agent_task_edge'][j]):
            continue
        p=np.arange(len(a))
        p[[i,j]]=p[[j,i]]
        aa=graph['agent_agent_edge']
        if np.array_equal(aa,aa[p][:,p]):
            return int(min(i,j)+1),True
    return q,False


def predict(model,graphs):
    actions=ORIGINAL_PREDICT(model,graphs)
    out=[]
    for (t,q),(graph,slots,context) in zip(actions,graphs,strict=True):
        # Cropping changes tasks only. The peer indices and public context are unchanged.
        chosen,exchangeable=canonical_query(graph,q)
        COUNTS['symmetric_queries']+=int(exchangeable)
        COUNTS['canonicalized_queries']+=int(chosen!=q)
        out.append((t,chosen))
    return out


def stamped(root,stage,spec,fn,inputs):
    assert stage=='timing'
    def measured():
        COUNTS.update(symmetric_queries=0,canonicalized_queries=0)
        return dict(fn(),**COUNTS)
    return ORIGINAL_CELL(root,STAGE,dict(spec,query_tie_break='exact_graph_transposition_lowest_id'),
                         measured,[*inputs,SOURCE])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('device')
    parser.add_argument('--uuid')
    parser.add_argument('--cpus',nargs='+',type=int)
    timed.cell=stamped
    mission_v3.predict_prepared=predict
    timed.collect_all(parser.parse_args())
