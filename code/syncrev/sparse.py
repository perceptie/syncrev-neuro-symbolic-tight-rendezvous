"""Inference-only public-task pruning with reversible local action indices."""
from collections import defaultdict

import numpy as np


def crop_tasks(obs, k, rank_mode="cosy_rate"):
    """Return the unchanged graph below the threshold, otherwise retain STAY and K legal tasks."""
    if rank_mode not in ("eta", "cosy_rate", "cosy_gain"):
        raise ValueError(f"unknown sparse rank mode {rank_mode}")
    if k is None:
        return obs, None, None
    if k < 1:
        raise ValueError("k must be positive")
    legal = np.flatnonzero(obs["task_mask"][1:]) + 1
    if len(legal) <= k:
        return obs, None, None
    a, t, edges = (obs[key] for key in ("agent_feats","task_feats","agent_task_edge"))
    focal = int(a[:,11].argmax())
    ids = obs["task_ids"]
    # Match the focal arrival definition in the native/reference CoSy operator.
    # Continuing the current leg uses its observed remaining time.
    eta = np.where(edges[focal,legal,3] > .5, a[focal,6], edges[focal,legal,0])
    keys = [ids[legal-1], eta]
    if edges.shape[-1] >= 13 and rank_mode != "eta":
        keys.append(-edges[focal,legal,11 if rank_mode == "cosy_rate" else 10])
    if edges.shape[-1] > 13:
        keys.append(-edges[focal,legal,13])
    ranked = np.lexsort(tuple(keys))
    slots = np.r_[0, np.sort(legal[ranked[:k]])]
    # Keep the original normalization scale and STAY indicators even if the current
    # commitment or most distant task is absent from the retained candidates.
    origin = a[focal,:2]
    scale = max(16.,float(np.abs(a[:,:2]-origin).max()),float(np.abs(t[1:,1:3]-origin).max()))
    commitment = edges[focal,:,3].astype(bool)
    confirmed = (a[:,10] > .5) & (a[:,5] == 1)
    severe = (confirmed[:,None] & (edges[:,:,3] > .5)).any(0)
    context = (scale, bool(commitment.any()), bool((severe & commitment).any()))
    graph = dict(obs, task_ids=ids[slots[1:]-1], task_feats=t[slots], task_mask=obs["task_mask"][slots],
                 agent_task_edge=np.ascontiguousarray(edges[:,slots,:]))
    return graph, slots, context


def predict_prepared(model, graphs):
    import torch
    from .model import batch_obs

    out = [None]*len(graphs)
    groups = defaultdict(list)
    for i,(o,slots,_) in enumerate(graphs):
        groups[(len(o["agent_feats"]),len(o["task_feats"]),slots is not None)].append(i)
    with torch.inference_mode():
        for (n,m,cropped),indices in groups.items():
            chunk = max(1,min(64,600_000//(n*n+2*n*m+m*m)))
            for start in range(0,len(indices),chunk):
                sub = indices[start:start+chunk]
                batch = [graphs[i][0] for i in sub]
                if cropped:
                    state = torch.tensor([graphs[i][2] for i in sub],dtype=torch.float32,device=model.device)
                    t,q,_ = model.actor(batch_obs(batch,model.device), public_context=state)
                else:
                    t,q = model.actor_logits(batch)
                actions = torch.stack((t.argmax(-1),q.argmax(-1)),dim=1).cpu().numpy()
                for i,(t,q) in zip(sub,actions):
                    slots = graphs[i][1]
                    out[i] = (int(slots[t]) if slots is not None else int(t),int(q))
    return out
