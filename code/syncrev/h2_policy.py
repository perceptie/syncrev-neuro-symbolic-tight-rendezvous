"""CPU rollout mirror of the trainable SyncRev Actor. PyTorch owns every weight."""
from functools import lru_cache
import numpy as np
from .numpy_policy import NumpySyncRevActor

@lru_cache(maxsize=3)
def load_actor(path):
    return NumpySyncRevActor(path)

class RolloutActor:
    def __init__(self,path,seed=None):
        self.net=load_actor(str(path))
        self.rng=np.random.default_rng(seed) if seed is not None else None
        self.history=[]
        self.prev_obs=None
    def choice(self,kind,logits,obs):
        if self.rng is None: return int(np.argmax(logits))
        logits=np.asarray(logits,float)
        action=int(np.argmax(logits+self.rng.gumbel(size=logits.shape)))
        norm=np.logaddexp.reduce(logits)
        self.history.append((kind,obs,action,float(logits[action]-norm)))
        return action
    def logits(self,obs):
        if obs is not self.prev_obs:
            self.prev_logits=self.net.logits(obs); self.prev_obs=obs
        return self.prev_logits
    def pull(self,env,i,obs):
        if env.protocol not in ("bi","pull","pribi") or env.status[i]!="waiting": return 0
        mask=env.surgical_mask(i,obs) if env.protocol=="pribi" else obs["query_mask"].copy()
        mask[1:] &= env.commitment==env.commitment[i]
        if not mask[1:].any(): return 0
        obs["query_mask"]=mask
        return self.choice("pull",self.logits(obs)[1],obs)
    def task(self,i,obs):
        return self.choice("task",self.logits(obs)[0],obs)
