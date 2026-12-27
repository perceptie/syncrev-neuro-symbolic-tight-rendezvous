import hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np
from .corridor_env import CorridorEnv
from .baselines import PCFAScreenBaseline, _View

ROOT=Path(__file__).resolve().parents[2]
@lru_cache
def get_fit():
    return (.05,.9)

def run(seed,controller,protocol,gamma,p_silent,budget,drop=None,audit=False,actor=None, tracefit=False, payload="full",adaptive=False, push_gate=None, severity_noise=0., packet_loss=0., **env_options):
    if actor is None and controller != "pcfa":
        raise ValueError("neural controller requires a V3 actor checkpoint")
    env=CorridorEnv(seed,protocol,gamma,p_silent,budget,drop,audit,
                    push_policy=push_gate, severity_noise=severity_noise, packet_loss=packet_loss,
                    reserve_graph=bool(actor and actor.net.config.get("reserve_graph")),
                    team_gate="soft" if actor and actor.net.config.get("reserve_graph") else None, **env_options,
                    q_fit=get_fit(),payload=payload,adaptive=adaptive,cosy=actor is not None and actor.net.config.get("cosy",False))
    pcfa=PCFAScreenBaseline() if controller=="pcfa" else None
    while not env.done:
        for i in env.begin_epoch():
            obs=env.get_agent_obs(i)
            query=env.pull_choice(i,obs)
            mask=obs["task_mask"]
            slots=np.flatnonzero(mask)
            if len(slots)==1 or (len(slots)==2 and slots[0]==0 and env.commitment_for(i,slots[1])==env.commitment[i]):
                task=int(slots[0])
            elif actor is not None: task=actor.task(i,obs)
            elif pcfa: task=pcfa._award(env,_View(obs,i))
            else: raise ValueError(controller)
            env.apply_single_agent(i,task,query)
        env.finish_epoch()
    m=env.metrics()
    h=hashlib.sha256()
    for key in ("tasks","skills","requirements","releases","depots","durations","weights","speeds"):
        h.update(np.asarray(getattr(env,key),dtype="<f8").tobytes())
    d=dict(seed=seed,layout=env.world.layout,controller=controller,protocol=protocol,gamma=gamma,
           p_silent=p_silent,B=env.query_budget,instance=h.hexdigest(),
           schedule=hashlib.sha256(repr(env.terrain).encode()).hexdigest(),time=float(env.t),
           success=m["success"],collisions=env.secondary,impacts=sum(map(len,env.hits.values())),
           sent=len(env.sent),push=sum(x[1]=="push" for x in env.sent),pull=sum(x[1]=="pull" for x in env.sent),
           delivered=len(env.receipts),pre_overdue=sum(x[-1] for x in env.sent),
           tasks=m["completed_tasks"],revisions=m["revisions_count"],reroutes=env.reroutes)
    d.update(trajectory=env.trajectory_hash.hexdigest(),send_times=[x[2] for x in env.sent],physical=env.physical.hexdigest(),eta_updates=env.eta_updates,map_updates=env.map_updates,clearances=env.clearances,caught=env.caught,evicted=env.evicted,substitutions=env.substitutions,payload=payload,adaptive=adaptive)
    if audit: d.update(receipts=env.receipts,sends=env.sent,pre=env.pre,prefix=env.prefix.hexdigest(),dropped=env.dropped)
    d.update(lost=env.lost, severity_noise=severity_noise, packet_loss=packet_loss, deadlock=m["deadlock"])
    if audit: d["payloads"]=env.payloads
    d["home"]=int(sum(env.status=="home"))
    if hasattr(env,"reserve_choices"): d["reserve_choices"]=env.reserve_choices
    if tracefit: d["trials"]=env.push_trials
    return d
