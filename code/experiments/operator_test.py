import json,time,platform,subprocess
from pathlib import Path
import numpy as np
from syncrev import cosy,cosy_reference as ref
from syncrev.env import SyncRevEnv
rng=np.random.default_rng(60241)
rows=[]
for trial in range(500):
    n=int(rng.integers(1,115));m=int(rng.integers(1,50));f=int(rng.integers(n))
    a=np.zeros((n,18),dtype=np.float32 if trial%2 else np.float64);t=np.zeros((m+1,17),np.float32)
    a[:,3]=rng.integers(0,2,n);a[:,6]=rng.uniform(0,25,n)
    a[:,13:18]=rng.integers(0,3,(n,5));t[:,3]=rng.uniform(.5,8,m+1);t[:,5]=rng.uniform(1,4,m+1)
    t[1:,7:12]=rng.integers(0,5,(m,5))
    e=np.zeros((n,m+1,13),np.float32)
    e[:,:,0]=rng.uniform(0,50,(n,m+1)) if trial%3 else rng.integers(0,4,(n,m+1))
    old=rng.integers(0,m+1,n);ix=np.flatnonzero(old)
    e[ix,old[ix],3]=1
    mask=rng.random(m+1)>.25;mask[0]=False
    b=e.copy();ref.prospective(a,t,b,f,mask)
    out=np.zeros((n,m+1,14),np.float32);out[:,:,:13]=e
    cosy.prospective(a,t,out,f,mask)
    flags=[]
    for j in np.flatnonzero(mask):
        avail=(old==0)|((old==j)&(a[:,3]<=0))
        flags.append(out[f,j,13]==np.all(a[avail,13:18].sum(0)>=t[j,7:12]))
    dif=np.max(np.abs(out[f,:,8:13]-b[f,:,8:13]),axis=0)
    rows.append(dict(trial=trial,n=n,m=m,dtype=str(a.dtype),dif=dif.tolist(),binary_errors=int(np.count_nonzero(~np.array(flags,bool)))))
result=dict(seed=60241,rows=rows,max_abs=np.max([x['dif'] for x in rows],axis=0).tolist(),binary_errors=sum(x['binary_errors'] for x in rows))
output = Path(__file__).resolve().parents[2]/'evidence/verification/operator_parity.json'
output.parent.mkdir(parents=True,exist_ok=True)
output.write_text(json.dumps(result))
print('max_abs',result['max_abs'],'binary_errors',result['binary_errors'],flush=True)
assert result["max_abs"] == [0.0]*5 and result["binary_errors"] == 0
