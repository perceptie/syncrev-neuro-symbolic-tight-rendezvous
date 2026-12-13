"""Paired disruption penalties and deployment trade-offs from frozen missions."""
from paired import HERE, P, S, U, H, ci, pair, sub, pd, np, weights, x


def verify_keys():
    keys = pd.read_csv(HERE/'instance_keys.csv.gz')
    by = ['suite','mode','family','N','M','mission','p']
    rows = sub(stage='core').groupby(by, dropna=False).size().rename('observed').reset_index()
    check = keys.merge(rows, how='outer', on=by, validate='one_to_one')
    assert (check.runs == check.observed).all() and check.runs.sum() == len(sub(stage='core'))
    assert keys.digest.str.fullmatch('[0-9a-f]{64}').all()
    for mode in ['makespan','horizon']:
        ids = sub(keys,suite='standard',mode=mode,family='MA-AT').pivot(
            index='mission',columns='p',values='digest')
        assert len(ids)==50 and ids[0].equals(ids[.45])
    return len(keys)


def gaps(model, ref, mode='makespan', metric='time'):
    block = sub(suite='standard', family='MA-AT',mode=mode)
    def fit(name,p):
        data = sub(block,p=p,model=name)
        if name==P or name in ('greedy','voi'):
            b=data.set_index('mission')[[metric]].sort_index()
            assert list(b.index)==list(range(200001,200051))
            return b.to_numpy()
        a = data.pivot(index='mission',columns='train',values=metric)
        assert list(a.columns)==[11,22,33,44,55] and list(a.index)==list(range(200001,200051))
        return a.to_numpy()
    return [fit(model,p)-fit(ref,p) for p in (0,.45)]


def crossed(d):
    n,k=d.shape
    assert np.isfinite(d).all()
    seeds=np.random.default_rng(314159).multinomial(k,np.ones(k)/k,100000)
    draws=((weights(n)@d)*seeds).sum(axis=1)/(n*k)
    return np.percentile(draws,[2.5,97.5])


def shortlist(model,n=150):
    data=sub(suite='blind_scale',N=n,model=model)
    return [sub(data,rank=r).set_index(['mission','train']).sort_index() for r in (None,'cosy_rate','eta')]


if __name__=='__main__':
    print('Instance groups verified:',verify_keys())
    for ref in (P,U,'h1_cosy_m','syncrev_m','voi','greedy','heteromrta_norev_m','mappo_rev_m',H):
        a,b=gaps(S,ref)
        change=b-a
        print('S minus', ref, 'p=0, p=.45, change, crossed limits and per-seed changes')
        print(*(ci(d.mean(axis=1)).round(3) for d in (a,b,change)),crossed(change).round(3),change.mean(axis=0).round(2))
    for model in (S,U,H):
        full,rate,eta=shortlist(model)
        assert full.index.equals(rate.index) and rate.index.equals(eta.index) and len(eta)==100
        print(model,'Full, rate, ETA (WT, on-site waiting per robot)')
        print(*(d[['wt','awt']].mean().round(4).values for d in (full,rate,eta)))
        for ref in (full,rate):
            delta=(eta[['wt','awt']]-ref[['wt','awt']]).groupby('mission').mean()
            print('paired',*(ci(delta[k]).round(3) for k in ('wt','awt')),
                  'joint increases',int((delta>0).all(axis=1).sum()),'of',len(delta))
            for k in ('wt','awt'):
                d=(eta[k]-ref[k]).unstack('train').values
                print(k, 'crossed',crossed(d).round(3))

    a=sub(suite='standard',mode='horizon',family='MA-AT',p=.45).copy()
    assert a.time.eq(120).all()
    a['uncommitted']=a.idle*a.time/100
    a['sum_wait']=a.uncommitted+a.awt
    for name in [H,'h1_cosy_h','softpen_50_h']:
        print(name,'idle, waiting on site, total and throughput',
              sub(a,model=name)[['uncommitted','awt','sum_wait','wt']].mean().values.round(4))
    for metric in ('uncommitted','awt','sum_wait','wt'):
        delta=pair(sub(a,model=H),sub(a,model='h1_cosy_h'),metric)
        print('H* minus H1-CoSy',metric,ci(delta).round(4),'positive',int(sum(delta>0)),'negative',int(sum(delta<0)))
