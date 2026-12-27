"""Check every surviving score and the forward KL top-two decision threshold."""
from pathlib import Path
import argparse
from itertools import product
import numpy as np
from scipy.special import logsumexp
from replay_summary import load, labels

def verify(path):
    df=load(path)
    with np.load(path.with_suffix('').with_suffix('.npz'),allow_pickle=False) as z:
        slots,lp,lq=z['slot'],z['full_logp'],z['short_logq']
    valid=slots>=0
    assert lp.shape==lq.shape==slots.shape==(len(df),17)
    assert valid[:,0].all() and np.all(np.diff(valid.astype(int),axis=1)<=0)
    assert np.all((np.diff(slots,axis=1)>0)|~valid[:,1:])
    assert (np.isneginf(lp)==~valid).all() and (np.isneginf(lq)==~valid).all()
    assert np.isfinite(lp[valid]).all() and np.isfinite(lq[valid]).all()
    row=np.arange(len(df))
    assert np.array_equal(slots[row,lp.argmax(1)],df.restricted)
    assert np.array_equal(slots[row,lq.argmax(1)],df.new)
    assert np.array_equal((slots==df.full.to_numpy()[:,None]).any(1),df.kept)
    np.testing.assert_allclose(logsumexp(lq,axis=1),0,atol=1e-12,rtol=0)
    logmass=logsumexp(lp,axis=1)
    conditional=lp-logmass[:,None]
    def divergence(x):
        diff=np.zeros_like(lq)
        diff[valid]=lq[valid]-x[valid]
        return (np.exp(lq)*diff).sum(1)
    inner=divergence(conditional)
    for key,val in [('trunc',-logmass),('shift',inner),('total',divergence(lp))]:
        np.testing.assert_allclose(df[key],val,atol=1e-12,rtol=0)
    assert (df.cropped.eq(0)|(valid.sum(1)>=16)).all()
    p2,p1=np.sort(conditional,axis=1)[:,-2:].T
    gap=np.exp(p1/2)-np.exp(p2/2)
    multi=valid.sum(1)>1
    threshold=np.full(len(df),np.inf)
    threshold[multi]=-np.log1p(-gap[multi]**2)
    assert np.isfinite(threshold[multi]).all()
    assert (inner[df.reranked]>=threshold[df.reranked]-1e-12).all()
    df['safe']=inner<threshold-1e-12
    assert not (df.safe&df.reranked).any()
    # Ties go to the earliest original slot. Only ranks inside J are available here.
    a=lp[row,lq.argmax(1)][:,None]
    prior=(lp>a)|((lp==a)&(slots<df.new.to_numpy()[:,None])&valid)
    df['old_rank']=1+prior.sum(axis=1)
    assert (df.old_rank.ne(1)==df.reranked).all()
    return df,threshold,inner

def finite_grid():
    # Include exact ties and construct a closest distribution with a tied maximum.
    n=0
    for k in (2,3,4):
        a=np.array(list(product(range(-1,2),repeat=k)),dtype=float)
        p=np.exp(a-logsumexp(a,axis=1,keepdims=True))
        for i,r in enumerate(p):
            j=a[i].argmax()
            b=np.argsort(-r,kind='stable')[1]
            h=-np.log1p(-(np.sqrt(r[j])-np.sqrt(r[b]))**2)
            t=r.copy()
            t[j]=t[b]=np.sqrt(r[j]*r[b])
            t/=t.sum()
            np.testing.assert_allclose(np.dot(t,np.log(t/r)),h,rtol=0,atol=1e-13)
            kl=(p*np.log(p/r)).sum(1)
            changed=a.argmax(1)!=j
            assert (kl[changed]>=h-1e-13).all()
            gain=(a-a[i])-(a[:,j]-a[i,j])[:,None]
            margin=a[i,j]-a[i]
            exact=((gain>margin)|((gain==margin)&(np.arange(k)<j))).any(1)
            assert (changed==exact).all()
            n+=len(p)
    print(n,'ordered pairs with ties, threshold and attaining ties verified')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file',type=Path,default=Path(__file__).with_name('replay.csv.gz'))
    finite_grid()
    df,H,D=verify(p.parse_args().file)
    print(len(df),'rows with slot-level checks')
    q=df[df.cropped==1]
    print(q.groupby(['N','rank']).agg(n=('new','size'),changed=('reranked','sum'),certified=('safe','sum')).to_string())
    print(q[q.N==150].groupby(['policy','rank']).agg(n=('new','size'),changed=('reranked','sum'),certified=('safe','sum')).to_string())
    print('certified',q.safe.sum(),'of',len(q),'actual crops, unchanged',(~q.reranked).sum())
    print('certified even after original exclusion',int((q.safe&q.dropped).sum()))
    print('reranked to prior rank 3 or lower',int((q.old_rank>=3).sum()))
    print('min KL above threshold among changes',min((D-H)[df.reranked]))
    print('closest absolute gap among crops',min(abs((D-H)[df.cropped==1])))
