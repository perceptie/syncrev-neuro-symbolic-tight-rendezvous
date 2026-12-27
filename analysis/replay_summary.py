"""Summarize the fixed-state diagnostic. Replicates sharing a ledger are not iid."""
from pathlib import Path
import numpy as np
import pandas as pd

labels={'tgsr_mixed_strict':'S','tgsr_mixed':'U','tgsr_strict_h':'H*'}
def load(path=Path(__file__).with_name('replay.csv.gz')):
    q=pd.read_csv(path)
    key=['N','M','mission','agent','policy','train','rank']
    assert len(q)==31200 and not q.duplicated(key).any()
    assert set(q.policy)==set(labels) and set(q['rank'])=={'eta','cosy_rate'}
    assert set(q.train)=={11,22,33,44,55}
    assert q.groupby(['N','mission','policy','train','rank']).size().eq(8).all()
    assert q.groupby('N').mission.nunique().to_dict()=={10:30,25:30,50:30,100:20,150:20}
    assert q.groupby(key[:-1]).full.nunique().eq(1).all()
    q['dropped']=q.kept.eq(0)
    q['switched']=q.full.ne(q.new)&~q.dropped
    q['reranked']=q.restricted.ne(q.new)
    q['same']=q.full.eq(q.new)
    assert q.dropped.equals(q.full.ne(q.restricted))
    assert (q.dropped.astype(int)+q.switched+q.same).eq(1).all()
    assert (q.eligible>16).equals(q.cropped.eq(1))
    assert (q.cropped.eq(1)|q.same).all()
    assert np.isfinite(q[['trunc','shift','total']]).all().all()
    assert (q.total-q.trunc-q['shift']).abs().max()<1e-10
    return q

def summary(q,by):
    return q.groupby(by).agg(n=('new','size'),drop=('dropped','sum'),switch=('switched','sum'),
        same=('same','sum'),rescore=('reranked','sum'),cut=('trunc','mean'),context=('shift','mean'),
        total=('total','mean'))

if __name__=='__main__':
    d=load()
    print('Paired filters, all initial states')
    print(summary(d,['N','rank']).round(5).to_string())
    print('Largest scale, by policy and ranking')
    print(summary(d[d.N==150],['policy','rank']).round(5).to_string())
    print('Actual crops only')
    print(summary(d[d.cropped==1],['N','rank']).round(5).to_string())
    print('Maximum log decomposition residual', (d.total-d.trunc-d['shift']).abs().max())
