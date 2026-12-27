"""Paired shared-wall transfer. All online decisions and physics use CPU/NumPy."""
import argparse
from functools import lru_cache
from pathlib import Path
from .learned_push import contact_features, keyed_event, prior_expected_stall
from .soft import RouteCost,Notice,theta,score,public_peers
from .gate_graph import GateGraph
from concurrent.futures import ProcessPoolExecutor
from importlib import metadata
import hashlib
import json
import math
import sys
import numpy as np
from .b2_bullet_base import PhysicsEnv,GATES,RADIUS
from .belief import survival_posterior,passive_adjusted_voi
from .corridor_env import CorridorEnv
from .h2_run import ROOT,get_fit
from .h2_policy import RolloutActor
from .baselines import _View,PCFAScreenBaseline
from .b2_jobs import writer

@lru_cache(maxsize=8)
def bullet_router(layout,hard):
    from .b2_bullet_base import _Navigation
    rects=GATES[layout]
    nav=_Navigation(layout,[r for i,r in enumerate(rects) if hard & (1<<i)])
    # Charge once per crossing of the door's centre plane, including inflation.
    segments=[(round(x/nav.grid)-1,(y-h-nav.inflation)/nav.grid,(y+h+nav.inflation)/nav.grid) for x,y,w,h in rects]
    return RouteCost(GateGraph(nav,segments))

class SharedGate(PhysicsEnv):
    public_pending_queries = False
    surgical_mask=CorridorEnv.surgical_mask
    pull_choice=CorridorEnv.pull_choice
    surgical_substitution=CorridorEnv.surgical_substitution
    def _ledger_geometry(self,*args):
        g=super()._ledger_geometry(*args)
        if self.protocol not in ("bi","pribi") or not self.query_budget: return g
        # Public capacity and lack of a delivered push; no hidden fault label.
        age=g["overdue"]
        active=(age>0)&g["active_leg"]
        if not active.any(): return g
        q0,q1=[min(.999,v*(1-self.silent)) if self.budget else 0. for v in self.q_fit]
        rho=self.prior_rho_belief
        no_push=rho*(1-q1)/(rho*(1-q1)+(1-rho)*(1-q0))
        p,m,v=survival_posterior(age[active],no_push,self.mu_s,self.mu_l,self.delta_min)
        g["p"][active],g["mean"][active],g["var"][active]=p,m,v
        g["voi"][active]=passive_adjusted_voi(p,None,None,self.cr,self.comm_latency,
                                               self.mu_s,self.mu_l,delta_min=self.delta_min,age=age[active])
        return g
    def __init__(self,s,p,actor=None,mode="makespan",loss=0., *, severity_noise=0., packet_loss=None, push_policy=None):
        if p not in ("passive","critical","severe","voi","generic","learned_hard","learned_soft","bi","pribi","pull"):
            raise ValueError(f"unknown shared-gate protocol {p}")
        self.protocol,self.actor,self.silent,self.q_fit=p,actor,.30,get_fit()
        self.p_stall=.30
        self.packet_loss = loss if packet_loss is None else packet_loss
        self.severity_noise = severity_noise
        if not (0 <= severity_noise <= 1 and 0 <= self.packet_loss <= 1):
            raise ValueError("invalid channel probability")
        self.push_policy = push_policy
        if p.startswith("learned_") and push_policy is None:
            raise ValueError("missing learned broadcast gate")
        self.maps=[{} for _ in range(10)]
        self.notes=[{} for _ in range(10)]
        self.inflight={}
        self.receiver_decisions=[]
        self.travel_cache={}
        self.fault_until=np.zeros(10)
        self.last_contact=[None]*10
        self.known_push=[{} for _ in range(10)]
        self.incident={}
        self.ledger=[]
        self.pull_spent=self.caught=self.evicted=self.substitutions=self.secondary=self.remote_replans=0
        super().__init__(s,"rooms" if s%2 else "aisles",query_budget=0 if p=="passive" else 8,cosy=bool(actor and actor.net.config.get("cosy")),mode=mode,
                         reserve_graph=bool(actor and actor.net.config.get("reserve_graph")),
                         team_gate="soft" if actor and actor.net.config.get("reserve_graph") else None,
                         allow_voluntary_idle=bool(actor and actor.net.config.get("reserve_graph")))
    def reset(self,seed=None,instance=None):
        if getattr(self,"client",-1)<0:
            return super().reset(seed,instance)
        if instance is not None:
            raise ValueError("3D gate missions are keyed by seed")
        args=(self._seed_base if seed is None else seed,self.protocol,self.actor,self.mode)
        options=dict(packet_loss=self.packet_loss,severity_noise=self.severity_noise,push_policy=self.push_policy)
        self.close()
        self.__init__(*args,**options)
        return self

    def believed_map(self,i):
        return sum(1<<g for g in self.maps[i])-1
    def active(self,i):
        return {g:n for g,n in self.notes[i].items() if g in self.maps[i]}
    def shape(self,i,notes):
        return sum(1<<g for g in self.maps[i] if g not in notes)
    def _route(self,i,index):
        notes=self.active(i)
        if not notes:return super()._route(i,index)
        hard=self.shape(i,notes)
        router=bullet_router(self.world.layout,hard)
        nav=router.g.world
        a,b=nav.nodes([self.position[i],self.goal[i]]).tolist()
        speed=self.speeds[i]
        start_time=self.t+np.linalg.norm(self.position[i]-nav.points[a])/speed
        nodes=router.route(a,b,0,notes,start_time,speed,self.protocol=="generic")
        nominal=router.nominal(a,b)
        old=[g for _,g in router.g.gates_on(nominal) if g in notes]
        new=[g for _,g in router.g.gates_on(nodes) if g in notes]
        if old:self.receiver_decisions.append(dict(t=self.t,i=int(i),nominal=old,chosen=new))
        if nodes==nominal: return super()._route(i,hard-1)
        path=nav.points[list(nodes)]
        if math.dist(path[0],self.position[i])>1e-10:path=np.vstack((self.position[i],path))
        if math.dist(path[-1],self.goal[i])>1e-10:path=np.vstack((path,self.goal[i]))
        if len(path)>2:
            diff=np.diff(path,axis=0)
            direction=diff/np.maximum(1e-12,np.linalg.norm(diff,axis=1,keepdims=True))
            path=path[np.r_[True,np.max(np.abs(np.diff(direction,axis=0)),axis=1)>1e-6,True]]
        self.routes[i]=path
        self.cursors[i]=min(1,len(path)-1)
        self.route_map[i]=index
        return np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
    def set_belief(self,i,g,until,remote=False):
        old=self.believed_map(i)
        self.maps[i][g]=max(until,self.maps[i].get(g,0.))
        if self.believed_map(i)!=old and self.status[i] in ("travel","returning"):
            self._route(i,self.believed_map(i))
            self.remote_replans+=int(remote)
        self._spatial=self._graph_geometry=None
    def refresh_beliefs(self):
        for i,m in enumerate(self.maps):
            if not m: continue
            old=self.believed_map(i)
            for g,expiry in list(m.items()):
                rect=GATES[self.world.layout][g]
                distance=np.linalg.norm(np.maximum(np.abs(self.position[i]-rect[:2])-rect[2:],0.))
                if self.t>=expiry or (distance<=self.view_radius and self.block!=g):
                    del m[g]
            if old!=self.believed_map(i):
                if self.status[i] in ("travel","returning"): self._route(i,self.believed_map(i))
                self._spatial=self._graph_geometry=None
    def _belief_travel(self,i,pos,ids,travel):
        index=self.believed_map(i)
        if index<0:return travel
        notes=self.active(i)
        if notes:
            if getattr(self,"travel_epoch",-1)!=self.t:
                self.travel_epoch=self.t
                self.travel_cache.clear()
            hard=self.shape(i,notes)
            key=(hard,tuple(notes.items()),pos.tobytes(),ids.tobytes())
            if key not in self.travel_cache:
                router=bullet_router(self.world.layout,hard)
                nav=router.g.world
                dest=nav.nodes(self.tasks[ids])
                end=np.linalg.norm(self.tasks[ids]-nav.points[dest],axis=1)
                rows=[]
                for p,v,a in zip(pos,self.speeds,nav.nodes(pos)):
                    start=np.linalg.norm(p-nav.points[a])
                    ds=router.distances(int(a),0,notes,self.t+start/v,v,self.protocol=="generic")
                    rows.append((ds[dest]+start+end)/v)
                self.travel_cache[key]=np.stack(rows)
            return self.travel_cache[key]
        return self.alternates[index].distance_matrix(pos,self.tasks[ids])/self.speeds[:,None]
    def _refresh_hazards(self):
        if not hasattr(self,"incident_labels"):
            self.incident_labels = {}
            previous_end = -1
            for window in self.hazards:
                if window["kind"]!="block": continue
                serial = int(max(window["begin"],previous_end+1))
                g = window["index"]
                rng = np.random.default_rng([self._seed_base,g,serial,7101])
                z = int(rng.random() < self.rho_sev)
                duration = self.delta_min + rng.exponential(1/self.mu_l) if z else rng.exponential(1/self.mu_s)
                window.update(begin=serial,end=serial+duration)
                self.incident_labels[g,serial] = z
                previous_end = int(np.ceil(window["end"]))
        previous=self.block
        super()._refresh_hazards()
        if self.block>=0 and self.block!=previous:
            # Take the incident key from the completed rigid-body installation.
            # The contact callback has no access to a future removal time.
            install=next(event for event in reversed(self.events) if event["kind"]=="block_installed")
            assert install["index"]==self.block
            self.physical_incident_key=install["scheduled"]
    def gate_contact(self,i):
        g=self.block
        if g<0 or self.status[i] not in ("travel","returning"):return
        serial=self.physical_incident_key
        key=(g,serial);seen=self.incident.setdefault(key,set())
        if i in seen:return
        self.secondary+=int(bool(seen));seen.add(i)
        true_z = self.incident_labels[g,serial]
        rng=np.random.default_rng([self._seed_base,i,int(self.leg[i]),g,serial,701])
        if rng.random()<self.p_stall:
            stall = self.delta_min+rng.exponential(1/self.mu_l) if true_z else rng.exponential(1/self.mu_s)
            self.fault_until[i]=self.t+stall
        muted=keyed_event(self.silent,self._seed_base,i,self.leg[i],g,serial,9173)
        z = true_z ^ int(keyed_event(self.severity_noise,self._seed_base,i,self.leg[i],g,serial,4711))
        expiry=self.t+(self.delta_min+1/self.mu_l if z else 1/self.mu_s)
        self.last_contact[i]=(g,expiry,int(self.leg[i]),bool(muted),z,serial)
        self.severe[i]=bool(z)
        self.regime[i]=z
        had_remote=g in self.active(i)
        self.notes[i].pop(g,None)
        if had_remote: self.maps[i].pop(g,None)
        self.set_belief(i,g,expiry)
        length=self._remaining_length(i)
        eta=self.t+prior_expected_stall(z)+length/self.speeds[i]
        if self.protocol=="passive" or muted or not self.budget or self.known_push[i].get(g,0)>self.t:return
        if self.protocol in ("severe","generic"):
            if not z: return
            if self.inflight.get((i,g),0)>self.t:return
            self.inflight[i,g]=self.t+.5
            return self.push_gate(i,g,expiry,eta,None)
        if self.protocol=="voi":
            if self.inflight.get((i,g),0)>self.t:return
            router=bullet_router(self.world.layout,0)
            generic=self.protocol=="generic"
            forecasts=router.forecasts(g,public_peers(self,i),self.active(i),self.t,generic)
            value=score(Notice(self.t,bool(z)),forecasts,generic)
            if value<theta(self.budget,self.query_budget):return
            self.inflight[i,g]=self.t+.5
            return self.push_gate(i,g,expiry,eta,value)
        if not self.protocol.startswith("learned_") and self.t>=self.nominal[i]:return
        rect=GATES[self.world.layout][g]
        traffic=0
        for j in np.flatnonzero((self.commitment>=0)&~self.arrival_ack):
            if i==j: continue
            path=self.world.route(self._estimated_public(j),self.tasks[self.commitment[j]])
            near=np.abs(path[:,:2]-rect[:2])<=np.array(rect[2:])+.28
            traffic+=int(near.all(1).any())
        coal=self.commitment[i]>=0 and self.count[self.commitment[i]]>1
        feat=contact_features(self.budget,self.query_budget,max(0.,eta-self.nominal[i]),z,coal,traffic,g,self.t<self.nominal[i])
        if self.push_policy is not None:
            send = self.push_policy(feat)
        else:
            send = (z or feat[1] >= .4) and (coal or traffic)
        if not send: return
        return self.push_gate(i,g,expiry,eta,None)
    def push_gate(self,i,g,expiry,eta,value):
        self.budget-=1
        mid=self.query_budget-self.budget
        self.ledger.append(dict(kind="push",id=mid,t=self.t,i=int(i),g=g,leg=int(self.leg[i]),voi=value))
        z, serial = self.last_contact[i][4:]
        self.ledger[-1].update(payload=(g,self.t,z,eta),serial=serial)
        self._schedule(self.t+.5,"shared_push",mid,i,int(self.leg[i]),g,expiry,eta,z)
    def _send_one(self,i,j,revised):
        mid=super()._send_one(i,j,revised)
        self.pull_spent+=1
        self.ledger.append(dict(kind="pull",id=mid,t=self.t,i=int(j),g=None,leg=int(self.leg[j])))
        return mid
    def recovery_time(self,j):return self.fault_until[j]
    def _can_leave(self,i):
        return self.status[i]!="fault" and self.gates.can_leave(self.status[i], self._sensed_arrivals()[i]-self.t,
                  self.t-self.last_check[i], self.fresh[i])
    def _handle(self,kind,args):
        if kind=="fault_clear":
            i,leg=args
            if self.leg[i]==leg and self.status[i]=="fault":
                self.status[i]="idle"; self._idle.add(i); self._new_feedback(i)
            return
        if kind not in ("shared_push","reply"):return super()._handle(kind,args)
        if kind=="shared_push":
            mid,j,leg,g,expiry,eta,regime=args
        else:
            i,j,leg,_,_=args
            mid=self._pending_ids.pop((i,j));self._pending.pop((i,j),None);self._pending_legs.discard((j,leg))
            if self.leg[j]!=leg or self.commitment[j]<0:return
            self._update_eta()
            eta,regime=self._sensed_arrivals()[j],self.regime[j]
            last=self.last_contact[j]
            reported_stationary=bool(last and last[3] and self.fault_until[j]>self.t)
            g,expiry=last[:2] if last and last[2]==leg else (-1,0)
        record=self.ledger[mid-1]
        record.update(receipt=self.t,g=int(g))
        if keyed_event(self.packet_loss,self._seed_base,j,leg,g,record.get("serial",-1),66773 if kind=="shared_push" else 66774):
            record["lost"]=True
            return
        record["lost"]=False
        if self.leg[j]==leg and self.commitment[j]>=0:
            for k in range(self.n_agents):self._knowledge[k,j]=(leg,eta,regime,self.t)
            self._new_feedback(sorted(self._members[self.commitment[j]]-{j}))
            if kind=="reply" and self.protocol=="pribi" and g>=0 and reported_stationary:
                self.surgical_substitution(j)
        if g>=0 and self.t<expiry:
            for k in range(self.n_agents):
                if self.protocol in ("severe","voi","generic","learned_soft"):
                    self.known_push[k][g]=record["t"]+120.
                    if k==j or (g in self.maps[k] and g not in self.notes[k]):continue
                    self.notes[k][g]=Notice(record["t"],bool(regime))
                    self.set_belief(k,g,record["t"]+120.,remote=True)
                else:
                    self.known_push[k][g]=expiry
                    self.set_belief(k,g,expiry,remote=k!=j)
        self._graph_geometry=self._spatial=None
    def _sensed_arrivals(self):
        return np.asarray([self.t + self._remaining_length(i)/self.speeds[i] +
            (prior_expected_stall(self.regime[i]) if self.regime[i]>=0 else 0.)
            if self.status[i] in ("travel","returning") else self.t for i in range(self.n_agents)])

    def _update_eta(self):
        super()._update_eta()
        halted=self.fault_until>self.t
        halted &= self.status=="travel"
        self.arrival[halted]+=self.fault_until[halted]-self.t

def one(args,output_folder=None, *, policy=None, ckpt=None, loss=0., severity_noise=0., push_policy=None):
    s,c,p,mode=args
    out=ROOT/output_folder/f"bullet_{s}_{c}_{p}_{mode}_{int(100*loss)}_{int(100*severity_noise)}.json" if output_folder else None
    pcfa=PCFAScreenBaseline()
    env=SharedGate(s,p,policy,mode,loss,severity_noise=severity_noise,push_policy=push_policy)
    try:
        while not env.done:
            for i in env.begin_epoch():
                o=env.get_agent_obs(i)
                q=0
                slots=np.flatnonzero(o["task_mask"])
                if len(slots)==1 or (len(slots)==2 and slots[0]==0 and env.commitment_for(i,slots[1])==env.commitment[i]):t=int(slots[0])
                else:t=policy.task(i,o) if policy else pcfa._award(env,_View(o,i))
                env.apply_single_agent(i,t,q)
            env.finish_epoch()
        assert "torch" not in sys.modules
        assert len(env.ledger)<=env.query_budget and (p!="pribi" or env.pull_spent<=2)
        assert metadata.version("pybullet")=="3.2.7"
        digest=hashlib.sha256()
        for key in ("tasks","skills","requirements","releases","depots","durations","weights","speeds"):
            digest.update(np.asarray(getattr(env,key),dtype="<f8").tobytes())
        result=dict(seed=s,controller=c,protocol=p,mode=mode,drop=loss,layout=env.world.layout,hz=env.hz,
                    pybullet=metadata.version("pybullet"),torch_loaded=False,instance=digest.hexdigest(),hazards=env.hazards,
                    metrics=env.metrics(),time=env.t,physics_ticks=env.tick,collisions=env.secondary,impacts=sum(map(len,env.incident.values())),
                    incidents={str(k):sorted(v) for k,v in env.incident.items()},messages=env.ledger,remote_replans=env.remote_replans,
                    receiver_decisions=env.receiver_decisions,caught=env.caught,substitutions=env.substitutions,home=int(sum(env.status=="home")),
                    installs=[e for e in env.events if e["kind"] in ("block_installed","block_removed")],
                    checkpoint_sha=hashlib.sha256(ckpt.read_bytes()).hexdigest() if policy else None)
        if hasattr(env,"reserve_choices"):result["reserve_choices"]=env.reserve_choices
        assert env.n_agents==10 and env.n_tasks==16 and env.hz==60 and env.limit==(120 if mode=="horizon" else 360)
        if mode=="makespan" and result["metrics"]["success"]:
            assert result["home"]==10
        result["severity_noise"]=severity_noise
        if out: writer(out,result)
        return result
    finally:env.close()
