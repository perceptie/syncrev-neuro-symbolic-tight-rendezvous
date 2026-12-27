"""Exploratory check. Resample missions and matched training-seed columns independently."""
from paired import *
def crossed(tag,l,r,key):
    def matrix(d):
        return d.pivot(index='mission',columns='train',values=key)
    a,b=matrix(l),matrix(r)
    assert a.index.equals(b.index) and a.columns.equals(b.columns)
    y=(a-b).to_numpy()
    assert np.isfinite(y).all()
    n,k=y.shape
    rng=np.random.default_rng(314159)
    si=rng.multinomial(k,np.ones(k)/k,size=100000)
    v=((weights(n)@y)*si).sum(axis=1)/(n*k)
    print(tag,key,'mean, mission interval',ci(y.mean(axis=1)).round(3),'crossed',np.percentile(v,[2.5,97.5]).round(3),'seed means',y.mean(axis=0).round(2))
if __name__=='__main__':
    for fam,p in [('MA-AT',.45),('SA-AT',.45),('SA-BT',.45),('MA-AT',.65)]:
        a=sub(mode='makespan',family=fam,p=p)
        crossed(fam+str(p),sub(a,model=S),sub(a,model=U),'time')
        crossed(fam+str(p)+' S-H1',sub(a,model=S),sub(a,model='h1_cosy_m'),'time')
    h=sub(mode='horizon',family='MA-AT',p=.45,train=[11,22,33])
    crossed('Penalty 5 - H*',sub(h,model='softpen_50_h'),sub(h,model=H),'wt')
    for model in [S,U,H]:
        a=sub(suite='blind_scale',model=model,N=150)
        crossed(model,sub(a,rank='eta'),sub(a,rank=None),'wt')
    for model in [S,U,'h1_cosy_m','syncrev_m']:
        a=sub(suite='fusion',model=model)
        crossed(model,sub(a,protocol='severe'),sub(a,protocol='passive'),'time')
    for model in [S,U]:
        for mode,key in [('makespan','time'),('horizon','wt')]:
            a=sub(suite='shared',mode=mode,model=model,loss=0,noise=0)
            crossed('3D '+model,sub(a,protocol='severe'),sub(a,protocol='passive'),key)
    for mode,key in [('makespan','time'),('horizon','wt')]:
        a=sub(mode=mode,family='MA-AT',p=.45,train=[11,22,33])
        for model in ('abl_no_edge_bias','abl_no_bidir_attn','abl_no_swiglu','abl_no_priv_critic','abl_no_aligned','cap_d64','cap_d256','cap_l1','cap_l3'):
            crossed(model,sub(a,model=model),sub(a,model=U),key)
