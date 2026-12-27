"""Prospective features derived exclusively from one robot's public/private actor graph."""
import numpy as np

CHANNELS = ("slack", "finishable", "coal_eta_with_i", "coal_eta_without_i",
            "marginal_gain", "coal_rate", "coal_sync_waste")

def prospective(a, task, edge, focal, candidates):
    """ETA and total wait of one feasible union of earliest per-skill suppliers.

    All reliable incumbents (apart from focal in the without case) are mandatory.
    Each integral skill demand is at most four on the locked generator. Partial
    selection keeps only this many candidates per skill, independent of fleet size.
    """
    cols = np.flatnonzero(candidates)
    if cols.size == 0:
        return
    n = len(a)
    member = edge[:,1:,3].astype(bool)
    old = np.where(member.any(1),member.argmax(1)+1,0)
    rem = a[:,6]
    duration = task[cols,3]
    wt = task[cols,5]
    req = task[cols,7:12].astype(np.int32)
    skill = a[:,13:18].astype(np.int32)
    arrival = edge[:,cols,0].T.copy()
    # A committed peer first completes its current leg and service. The only
    # available onward geometry is its observed current-position travel edge.
    arrival += np.where(old,rem+task[old,3],0.)
    match = old[None,:] == cols[:,None]
    arrival = np.where(match,rem,arrival)
    reliable = match & (a[:,3] <= 0)
    reliable[:,focal] = False
    own = np.where(old[focal]==cols,np.float32(rem[focal]),edge[focal,cols,0])
    compulsory = reliable @ skill
    deficit0 = np.maximum(0,req-compulsory)
    deficit1 = np.maximum(0,deficit0-skill[focal])
    last = np.max(np.where(reliable,rem,0.),axis=1)
    with_start = np.maximum(last,own)
    without_start = last.copy()
    chosen = reliable.copy()
    peer_eta = np.where(reliable,np.inf,arrival)
    peer_eta[:,focal] = np.inf
    rows = np.arange(len(cols))[:,None]
    for k in range(skill.shape[1]):
        need0, need1 = deficit0[:,k], deficit1[:,k]
        depth = int(need0.max(initial=0))
        if not depth:
            continue
        ids = np.flatnonzero(skill[:,k])
        if not len(ids):
            without_start[need0>0] = np.inf
            with_start[need1>0] = np.inf
            continue
        v = peer_eta[:,ids]
        depth = min(depth,len(ids))
        top = np.argpartition(v,depth-1,axis=1)[:,:depth]
        times = v[rows,top]
        rank = np.argsort(times,axis=1,kind="stable")
        ids_top = ids[top[rows,rank]]
        times = times[rows,rank]
        quantities = np.where(np.isfinite(times),skill[ids_top,k],0)
        running = quantities.cumsum(1)
        for need,starts in ((need0,without_start),(need1,with_start)):
            covers = running >= need[:,None]
            cutoff = times[np.arange(len(cols)), covers.argmax(1)]
            starts[:] = np.maximum(starts,np.where(need==0,0.,np.where(covers.any(1),cutoff,np.inf)))
        take = (running-quantities < need1[:,None]) & (quantities>0)
        r,d = np.nonzero(take)
        chosen[r,ids_top[r,d]] = True
    # Missing suppliers carry a finite, explicitly marked opportunity time for
    # numerical learning. A missing with-focal coalition has zero throughput.
    miss = ~np.isfinite(with_start)
    penalty = 2*(arrival.max(1)+duration+1)
    start = np.where(miss,penalty,with_start)
    eta_with = start+duration
    eta_without = np.where(np.isfinite(without_start),without_start,penalty)+duration
    wait = np.maximum(0.,start-own)+np.where(chosen,np.maximum(0.,start[:,None]-arrival),0.).sum(1)
    edge[focal,cols,8:] = np.column_stack((eta_with,eta_without,wt*(eta_without-eta_with),
                                         np.where(miss,0.,wt/np.maximum(1.,eta_with)),wait))

def add_cosy(a, task, edge, mask, focal, horizon_mode, remaining, horizon):
    agent = np.empty((len(a),20),np.float32)
    agent[:,:18] = a
    agent[:,18] = remaining/horizon if horizon_mode else 1.
    agent[:,19] = float(horizon_mode)
    if horizon_mode:
        edge[:,:,6] = remaining - edge[:,:,5]
        edge[:,:,7] = edge[:,:,5] <= remaining
        mask[1:] &= edge[focal,1:,7].astype(bool)
        if not mask.any():
            mask[0] = True
    else:
        edge[:,:,6:8] = 1.
    candidates = mask.copy()
    candidates[0] = False
    prospective(a,task,edge,focal,candidates)
    return agent
