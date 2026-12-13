"""Closed-loop physical gate experiment. Only the contact handler/oracle reads gate truth."""
from .soft import Notice, RouteCost, SOFT, public_peers, score, theta, tick_trajectory
import hashlib
import json
import math
import struct
import numpy as np
from .learned_push import contact_features, keyed_event, prior_expected_stall
from .env import SyncRevEnv
from .belief import survival_posterior, passive_adjusted_voi


class CorridorEnv(SyncRevEnv):
    public_pending_queries = False
    def __init__(self, seed, protocol="bi", gamma=1., p_silent=.25, budget=8,
                 drop=None, audit=False, push_policy=None, q_fit=(.05,.9), payload="full", adaptive=False, cosy=False, severity_noise=0., packet_loss=0.,
                 layout=None, n_agents=12, n_tasks=30, t_cap=360., reserve_graph=None, team_gate="soft", dynamic_bridge=False):
        self.dynamic_bridge = dynamic_bridge
        self.severity_noise, self.packet_loss = severity_noise, packet_loss
        if not (0 <= severity_noise <= 1 and 0 <= packet_loss <= 1):
            raise ValueError("invalid sensor/channel probability")
        if not (0<=gamma<=1 and 0<=p_silent<=1): raise ValueError("invalid hazard probability")
        if protocol not in {"oracle","passive","pull","bi","pribi","critical","naive","learned_hard"} | SOFT:
            raise ValueError(f"unknown public communication protocol {protocol}")
        self.gamma,self.silent,self.protocol=gamma,p_silent,protocol
        self.drop,self.audit,self.push_policy=drop,audit,push_policy
        self.q_fit=q_fit
        if payload not in ("full","gate","eta"):
            raise ValueError("payload must be full, gate or eta")
        self.payload,self.adaptive,self.p_stall=payload,adaptive,.30
        super().__init__(n_agents,n_tasks,"MA-AT","makespan",layout or ("rooms" if seed%2 else "aisles"),seed,
                         query_budget=0 if protocol in ("oracle", "passive") else budget,
                         oracle_full_info=protocol=="oracle",
                         t_cap=t_cap,cosy=cosy,team_gate=team_gate if cosy else None,reserve_graph=cosy if reserve_graph is None else reserve_graph,allow_voluntary_idle=bool(cosy if reserve_graph is None else reserve_graph),open_divisor=2.5)
    def reset(self, seed=None, instance=None):
        super().reset(seed,instance)
        n=self.n_agents
        if self.dynamic_bridge:
            from .gate_graph import GateGraph
            if not hasattr(self.world,"_bridge_cut"):
                self.world._bridge_cut = GateGraph(self.world,[(20,0,40)],require_bypass=False)
            self.graph=self.world._bridge_cut
        else:
            self.graph=self.world.corridor_graph
        self.bridge_retries = 0
        self.nonfocus_evictions = 0
        self.terrain=self._schedule_gates()
        self.local=[{} for i in range(n)]
        self.notes=[{} for i in range(n)]
        self.inflight={}
        self.notices_sent={}
        self.trajectory_hash=hashlib.sha256()
        self.router=RouteCost(self.graph) if self.protocol in SOFT else None
        self.closed={}
        self.reports=[None]*n
        self.broadcast=[{} for i in range(n)]
        self.version=np.zeros(n,int)
        self.start_move=np.zeros(n)
        self.until=np.zeros(n)
        self.immobile=np.zeros(n)
        self.hits={}; self.secondary=0
        self.physical=hashlib.sha256()
        self.pull_spent=self.substitutions=self.caught=self.evicted=self.clearances=self.map_updates=self.eta_updates=0
        self.muted=np.zeros(n,bool)
        self.payloads = {}
        self.packet_incident = {}
        self.contact_serial = {}
        self.first_seen = {}
        self.lost = []
        self.sent=[]; self.receipts=[]; self.pre={}; self.dropped=None
        self.push_trials=[]; self.reroutes=0
        self.prefix=hashlib.sha256()
        self.task_nodes=self.world.nodes(self.tasks)
        self.belief_cache={}
        return self
    def _schedule_gates(self):
        intervals=[]
        for gate in range(len(self.graph.segments)):
            rng=np.random.default_rng([self._seed_base,gate,18283])
            t=rng.uniform(0,8)
            serial=0
            while t<self.limit:
                z=int(rng.random()<self.rho_sev)
                duration=self.delta_min+rng.exponential(1/self.mu_l) if z else rng.exponential(1/self.mu_s)
                if rng.random()<self.gamma:
                    window=(gate,serial,float(t),float(t+duration),z)
                    intervals.append(window)
                    self._schedule(t,"gate_on",window)
                    self._schedule(t+duration,"gate_off",window)
                t+=duration+4+rng.exponential(12)
                serial+=1
        return intervals
    def _record(self, *data):
        if self.audit:
            self.prefix.update((repr(data)+"\n").encode())
    def _recover(self,ids):
        super()._recover(ids)
        if not self.dynamic_bridge or self.focus < 0: return
        # D2 only releases overdue, unacknowledged non-focus legs. Robots remain
        # eligible for the focus, and physical stalls survive reassignment.
        stale = np.flatnonzero((self.commitment>=0) & (self.commitment!=self.focus)
                               & (self.status=="travel") & ~self.arrival_ack
                               & (self.t>self.nominal+self.gates.recovery_after))
        for j in stale:
            self._integrate_idle()
            self.position[j]=self._position(j).copy()
            self._broadcast_pos[j]=self._estimated_public(j)
            self._broadcast_time[j]=self.t
            self._on_grid[j]=False
            self._unassign(j)
            self.version[j]+=1
            self.leg[j]+=1
            self.status[j]="idle"
            self._idle.add(int(j))
            self.nonfocus_evictions+=1
            self._dirty=True

    def _mask(self,i):
        return sum(1<<g for g in self.local[i])
    def _belief_travel(self,i,pos,ids,travel):
        mask=self._mask(i)
        notes=self.notes[i]
        if notes:
            k=(mask,tuple(notes.items()),ids.tobytes(),pos.tobytes())
            if k not in self.belief_cache:
                starts=self.world.nodes(pos)
                offsets=np.linalg.norm(pos-self.world.points[starts],axis=1)
                rows=[(self.router.distances(int(a),mask,notes,self.t+offsets[k]/v,v,self.protocol=="generic")[self.task_nodes[ids]]+offsets[k])/v for k,(a,v) in enumerate(zip(starts,self.speeds))]
                self.belief_cache[k]=np.stack(rows)
            return self.belief_cache[k]
        if not mask: return travel
        # Cache within the current decision epoch for agents with identical public/local sights.
        k=(mask,ids.tobytes(),pos.tobytes())
        if k not in self.belief_cache:
            nodes=self.world.nodes(pos)
            offsets=np.linalg.norm(pos-self.world.points[nodes],axis=1)
            ds=np.stack([self.graph.tree(mask,int(g))[0][nodes] for g in self.task_nodes[ids]],axis=1)
            detour=(ds+offsets[:,None])/self.speeds[:,None]
            self.belief_cache[k]=np.where(np.isfinite(detour),detour,travel+self.dt)
        return self.belief_cache[k]
    def begin_epoch(self,**kwargs):
        self.belief_cache.clear()
        return super().begin_epoch(**kwargs)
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
    def _sense_epoch(self):
        super()._sense_epoch()
        if self.gamma==0: return
        # Evidence of normal progress predating nominal crossing cannot diagnose a later unseen stall.
        stale=(self._seen_z<0)&(self._seen_time<self.t-1e-8)&(self.t>self.nominal)
        self._seen_leg[stale]=-1
    def _position(self,i):
        if self.gamma==0: return super()._position(i)
        if self.status[i] not in ("travel","returning"): return self.position[i]
        cum,path=self.cumulative[i],self.path[i]
        s=(self.t-self.start_move[i])*self.speeds[i]
        if s<=0 or len(cum)==1: return path[0]
        if s>=cum[-1]: return path[-1]
        k=cum.searchsorted(s,side="right")-1
        return path[k]+(path[k+1]-path[k])*((s-cum[k])/(cum[k+1]-cum[k]))
    def _schedule(self,t,kind,*args):
        if kind=="push_receipt":
            mid, i, leg, eta, z, g, expiry = args
            self.packet_incident[mid] = (g,self.contact_serial.get((i,leg,g),-1))
            if self.payload=="gate":
                self.payloads[mid] = (int(g),float(self.t))
                args = mid,i,leg,None,None,g,None
            elif self.payload=="eta":
                self.payloads[mid] = (float(self.t),float(eta))
                args = mid,i,leg,eta,None,-1,None
            else:
                self.payloads[mid] = (int(g),float(self.t),int(z),float(eta))
        if kind=="arrive" and self.gamma!=0:
            # Each replacement route schedules a new tokenized arrival.
            return
        super()._schedule(t,kind,*args)
    def _travel(self,i,j):
        # Preserve the original keyed Phase-1 leg draws at gamma=0.
        if self.gamma==0:
            super()._travel(i,j)
            self.reports[i]=None
            self._record("dispatch",float(self.t),int(i),int(j),int(self.leg[i]))
            if self.regime[i]>=0:
                rng=np.random.default_rng([self._seed_base,int(i),int(self.leg[i]),1681])
                self._contact(i,-1,-1,int(self.regime[i]),self.arrival[i]-self.nominal[i],rng.random()<self.silent)
            return
        anchor=self._next_anchor(i) if self.status[i]=="travel" else None
        super()._travel(i,j)
        delay=self.arrival[i]-self.nominal[i]
        if self.gamma and delay and np.random.default_rng([self._seed_base,int(i),int(self.leg[i]),983]).random()<self.gamma:
            delay=0.
            self.regime[i]=-1
        self.reports[i]=None
        self.until[i]=max(self.immobile[i],self.t+delay)
        self._plan(i,self.position[i],self.until[i]-self.t,anchor)
        self._record("dispatch",float(self.t),int(i),int(j),int(self.leg[i]))
        if delay>1e-9:
            rng=np.random.default_rng([self._seed_base,int(i),int(self.leg[i]),1681])
            self._contact(i,-1,-1,int(self.regime[i]),delay,rng.random()<self.silent)
    def _next_anchor(self,i):
        pos=self._position(i)
        if np.allclose(pos/self.world.grid,np.rint(pos/self.world.grid),atol=1e-9,rtol=0): return None
        s=max(0.,(self.t-self.start_move[i])*self.speeds[i])
        k=min(len(self.path[i])-1,int(self.cumulative[i].searchsorted(s+1e-9,side="right")))
        return self.path[i][k]
    def _plan(self,i,start,delay=0.,anchor=None):
        start=np.asarray(start,float).copy()
        j=self.commitment[i]
        dest=self.tasks[j] if j>=0 else self.depots[i]
        mask=self._mask(i)
        a,b=self.world.nodes([start if anchor is None else anchor,dest]).tolist()
        # A true cut has no bypass. Retain the goal and retry the same crossing.
        if self.dynamic_bridge and not np.isfinite(self.graph.tree(mask,b)[0][a]):
            mask=0
        if self.notes[i]:
            connector=np.linalg.norm(self.world.points[a]-start)
            nodes=self.router.route(a,b,mask,self.notes[i],self.t+connector/self.speeds[i],self.speeds[i],self.protocol=="generic")
        elif mask:
            nodes=self.graph.route(mask,a,b)
        else:
            canonical=self.world._grid_route(min(a,b),max(a,b))
            nodes=canonical if a<=b else canonical[::-1]
        path=self.world.points[list(nodes)]
        connector=np.linalg.norm(path[0]-start)>1e-9
        if connector: path=np.vstack((start,path))
        if np.linalg.norm(dest-path[-1])>1e-9: path=np.vstack((path,dest))
        cum=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        self.position[i]=start
        self.path[i],self.cumulative[i]=path,cum
        self.start_move[i]=self.t+delay
        self.arrival[i]=self.start_move[i]+cum[-1]/self.speeds[i]
        tick_trajectory(self,i)
        self.version[i]+=1
        token=(int(i),int(self.leg[i]),int(self.version[i]))
        for k,g in self.graph.gates_on(nodes):
            self._schedule(self.start_move[i]+cum[k+int(connector)]/self.speeds[i],"cross",*token,g)
        self._schedule(self.arrival[i],"gate_arrive",*token)
        if self.audit: self._record("plan",float(self.t),token,float(self.arrival[i]),mask,tuple(nodes))
        self._spatial=self._graph_geometry=None
    def _replan(self,i):
        if self.status[i] not in ("travel","returning"): return
        pos=self._position(i).copy()
        self._plan(i,pos,max(0.,self.until[i]-self.t),self._next_anchor(i))
        self.reroutes+=1
    def _learn(self,i,g,expiry):
        if g<0 or expiry<=self.t: return
        old=self.local[i].get(g,0.)
        if old>=expiry-1e-9: return
        self.local[i][g]=expiry
        self._schedule(expiry,"forget",i,g,expiry)
        if not old: self._replan(i)
    def _traffic(self,i,g):
        if g<0: return 0
        # Public intention origins/destinations, with the sender's prior map for this gate.
        mask=self._mask(i)
        if self.protocol=="softcritical":
            mask |= sum(1<<gate for gate,end in self.broadcast[i].items() if end>self.t)
        traffic=0; mask &= ~(1<<g)
        for k in np.flatnonzero((self.commitment>=0)&~self.arrival_ack):
            if i==k: continue
            a,b=self.world.nodes([self._estimated_public(k),self.tasks[self.commitment[k]]])
            if mask: nodes=self.graph.route(mask,int(a),int(b))
            else:
                route=self.world._grid_route(min(a,b),max(a,b))
                nodes=route if a<=b else route[::-1]
            traffic+=any(gate==g for _,gate in self.graph.gates_on(nodes))
        return traffic
    def _public_eta(self, i, z):
        if self.status[i] not in ("travel", "returning"):
            return self.t
        cum = self.cumulative[i]
        if self.gamma and hasattr(self, "start_move"):
            path = self.path[i]
            if len(path)<2: return self.t + (prior_expected_stall(z) if z>=0 else 0.)
            point = self._position(i)  # current sensor reading supplied by the plant
            segment = np.diff(path,axis=0)
            denom = np.maximum((segment*segment).sum(1),1e-16)
            ratio = np.clip(((point-path[:-1])*segment).sum(1)/denom,0.,1.)
            nearest = int(np.argmin(((path[:-1]+ratio[:,None]*segment-point)**2).sum(1)))
            traveled = cum[nearest]+ratio[nearest]*(cum[nearest+1]-cum[nearest])
            remaining = max(0.,cum[-1]-traveled)/self.speeds[i]
        else:
            # The remaining geometric leg follows the publicly announced route.
            remaining = self.world.distance_matrix([self._position(i)], [self.tasks[self.commitment[i]] if self.commitment[i]>=0 else self.depots[i]])[0,0]/self.speeds[i]
        return self.t + remaining + (prior_expected_stall(z) if z >= 0 else 0.)

    def _sensed_arrivals(self):
        return np.asarray([self._public_eta(j, self.regime[j]) for j in range(self.n_agents)])

    def _contact(self,i,g,serial,z,penalty,fault):
        # z is the locally observed label. The physical stall draw stays private.
        public_eta = self._public_eta(i,z)
        penalty = max(0., public_eta-self.nominal[i])
        self.contact_serial[i, int(self.leg[i]), g] = serial
        expiry=self.t+(self.delta_min+1/self.mu_l if z else 1/self.mu_s)
        if self.adaptive and g>=0 and z:
            age=self.t-self.first_seen.setdefault((i,g,serial),self.t)
            expiry=self.t+max(0.,self.delta_min-age)+1/self.mu_l
        self.reports[i]=(g,expiry)
        self.muted[i]=fault
        self.regime[i]=z
        self._record("contact",float(self.t),int(i),g,serial,bool(fault))
        if self.protocol in ("severe","voi","generic"):
            if g<0 or fault or self.budget<=0 or self.broadcast[i].get(g,0)>self.t or self.inflight.get((i,g),0)>self.t: return
            note=Notice(self.t,bool(z))
            generic=self.protocol=="generic"
            if self.protocol in ("severe","generic"):
                push=bool(z)
            else:
                forecasts=self.router.forecasts(g,public_peers(self,i),self.notes[i],self.t,generic)
                push=score(note,forecasts,generic)>=theta(self.budget,self.query_budget)
            if not push:return
            self.budget-=1
            mid=self.query_budget-self.budget
            self.sent.append((mid,"push",float(self.t),int(i),int(i),int(self.leg[i]),g,bool(self.t<self.nominal[i])))
            self.notices_sent[mid]=note
            self.inflight[i,g]=self.t+self.comm_latency/2
            self._schedule(self.t+self.comm_latency/2,"push_receipt",mid,i,int(self.leg[i]),float(public_eta),z,g,expiry)
            return
        if self.protocol not in ("naive","critical","bi","pribi","softcritical","learned_hard","learned_soft") or self.budget<=0 or fault: return
        if self.protocol in ("bi","critical","pribi","softcritical") and self.t>=self.nominal[i]:
            self.push_trials.append((z,False))
            return
        traffic=self._traffic(i,g)
        task=self.commitment[i]
        coalition=int(task>=0 and self.count[task]>1)
        x=contact_features(self.budget,self.query_budget,penalty,z,coalition,traffic,g,self.t<self.nominal[i])
        if self.protocol.startswith("learned_") and self.push_policy is None:
            raise ValueError("learned protocol requires a trained broadcast gate")
        unshared=(g<0 or self.broadcast[i].get(g,0.)<=self.t)
        critical=(z==1 or penalty>=4.) and (coalition or traffic) and unshared
        push=(self.protocol=="naive" or (unshared and self.push_policy(x) if self.push_policy else critical))
        self.push_trials.append((z,bool(push)))
        self._record("push_decision",float(self.t),int(i),bool(push))
        if push:
            self.budget-=1
            mid=self.query_budget-self.budget
            if self.protocol in ("softcritical","learned_soft"): self.notices_sent[mid]=Notice(self.t,bool(z))
            self.sent.append((mid,"push",float(self.t),int(i),int(i),int(self.leg[i]),g,bool(self.t<self.nominal[i])))
            self._schedule(self.t+self.comm_latency/2,"push_receipt",mid,i,int(self.leg[i]),
                           float(public_eta),z,g,expiry)
    def _receipt(self,mid,kind,i,leg,eta,z,g,expiry,reported_stationary=False):
        link_gate, serial = self.packet_incident.get(mid,(g,self.contact_serial.get((i,leg,g),-1)))
        if keyed_event(self.packet_loss,self._seed_base,i,leg,link_gate,serial,66773 if kind=="push" else 66774):
            self.lost.append(mid)
            return
        self.receipts.append((mid,kind,float(self.t),int(i),int(leg),int(g)))
        if self.audit:
            self._record("pre-receipt",mid,kind,float(self.t),self.physical.hexdigest(),
                         tuple(self.status),tuple(self.commitment.tolist()),tuple(self.leg.tolist()),
                         tuple(self.arrival.tolist()),tuple(self.nominal.tolist()),tuple(self.until.tolist()),
                         tuple(self.finished.tolist()),tuple(tuple(sorted(x.items())) for x in self.local))
            self._record("c2_pre",self.trajectory_hash.hexdigest(),tuple(tuple(sorted(x.items())) for x in self.notes))
            self.pre[mid]=(self.prefix.hexdigest(),self.query_budget-self.budget)
        if mid==self.drop:
            self.dropped=mid
            return
        current=self.leg[i]==leg and self.commitment[i]>=0
        if current and self.payload!="gate":
            # Only the transmitted ETA and public nominal enter the receiver label.
            z=int(eta-self.nominal[i]>=self.delta_min/2) if self.payload=="eta" else int(z)
            self.eta_updates+=1
            for k in range(self.n_agents): self._knowledge[k,i]=(leg,eta,z,self.t)
            self._new_feedback(sorted(self._members[self.commitment[i]]-{i}))
        if kind=="pull" and current and self.protocol=="pribi" and g>=0 and reported_stationary:
            self.surgical_substitution(i)
        if self.protocol in SOFT and g>=0 and self.payload!="eta":
            note=self.notices_sent[mid] if self.payload!="gate" else Notice(self.t,True)
            expiry=note.time+120.
            self.map_updates+=1
            for k in range(self.n_agents):
                # Matched Critical sender uses B2's original 45 s map and
                # duplicate TTL. Its soft receiving/navigation memory is separate.
                self.broadcast[k][g]=self.t+45. if self.protocol=="softcritical" else expiry
                if k==i:continue
                self.notes[k][g]=note
                self._schedule(expiry,"soft_forget",k,g,note.time)
                self._replan(k)
            self._graph_geometry=self._spatial=None
            self._record("receipt",mid,kind,float(self.t))
            return
        if self.payload=="gate" and g>=0:
            # Bare gate ID conveys no regime or predicted reopen time.
            expiry=self.t+self.delta_min+1/self.mu_l
        if self.payload!="eta" and g>=0 and expiry>self.t:
            self.map_updates+=1
            for k in range(self.n_agents):
                self.broadcast[k][g]=max(expiry,self.broadcast[k].get(g,0.))
                self._learn(k,g,expiry)
        self._record("receipt",mid,kind,float(self.t))
        self._graph_geometry=self._spatial=None
    def _send_one(self,i,j,revised):
        self.pull_spent+=1
        mid=super()._send_one(i,j,revised)
        self.sent.append((mid,"pull",float(self.t),int(i),int(j),int(self.leg[j]),-1,False))
        self._record("ping",mid,int(i),int(j),float(self.t))
        return mid
    def _can_leave(self,i):
        return self.status[i]!="fault" and self.gates.can_leave(self.status[i], self._public_eta(i,self.regime[i])-self.t,
                  self.t-self.last_check[i], self.fresh[i])
    def _handle(self,kind,args):
        if kind=="fault_clear":
            i,leg=args
            if self.leg[i]==leg and self.status[i]=="fault":
                self.status[i]="idle"; self._idle.add(i); self._new_feedback(i)
            return
        if kind in ("gate_on","gate_off"):
            (win,)=args
            g,serial,_,end,z=win
            if kind=="gate_on":
                self.closed[g]=win
                if self.protocol == "oracle":
                    for i in range(self.n_agents):
                        self._learn(i, g, end)
            else:
                self.closed.pop(g,None)
            return
        if kind=="soft_forget":
            i,g,t=args
            if g in self.notes[i] and self.notes[i][g].time==t:
                del self.notes[i][g]
                self._replan(i)
            return
        if kind=="forget":
            i,g,end=args
            if self.local[i].get(g)==end:
                del self.local[i][g]
                self._replan(i)
            return
        if kind in ("cross","gate_arrive"):
            i,leg,version,*gate=args
            if self.leg[i]!=leg or self.version[i]!=version or self.status[i] not in ("travel","returning"): return
            if kind=="gate_arrive":
                return super()._handle("arrive",(i,leg))
            g=gate[0]
            if g not in self.closed:
                if self.adaptive:
                    self.clear_gate(g,i)
                return
            _,serial,_,end,z=self.closed[g]
            key=(g,serial)
            seen=self.hits.setdefault(key,set())
            if self.dynamic_bridge and i in seen:
                self.bridge_retries+=1
                self.until[i]=max(self.until[i],self.t+self.dt)
                self._plan(i,self._position(i).copy(),self.until[i]-self.t)
                return
            if i not in seen:
                self.secondary+=int(bool(seen)); seen.add(i)
            x=self._position(i).copy()
            rng=np.random.default_rng([self._seed_base,g,serial,i,leg,701])
            drive_fault=rng.random()<self.p_stall
            sampled=self.delta_min+rng.exponential(1/self.mu_l) if z else rng.exponential(1/self.mu_s)
            stall=sampled if drive_fault else 0.
            comm_rng=np.random.default_rng([self._seed_base,g,serial,i,leg,9173])
            fault=comm_rng.random()<self.silent
            self.physical.update(repr((self.t,i,leg,g,serial,stall)).encode())
            z ^= int(keyed_event(self.severity_noise,self._seed_base,i,leg,g,serial,4711))
            self.immobile[i]=self.until[i]=self.t+stall
            expiry=self.t+(self.delta_min+1/self.mu_l if z else 1/self.mu_s)
            if self.adaptive and z:
                expiry=self.t+max(0.,self.delta_min-(self.t-self.first_seen.setdefault((i,g,serial),self.t)))+1/self.mu_l
            self.notes[i].pop(g,None)
            self.local[i][g]=expiry
            self._schedule(expiry,"forget",i,g,expiry)
            if self.dynamic_bridge:
                self.until[i]=max(self.until[i],self.t+self.dt)
            self._plan(i,x,self.until[i]-self.t)
            self._contact(i,g,serial,z,0.,fault)
            return
        if kind=="push_receipt":
            mid,i,leg,eta,z,g,expiry=args
            return self._receipt(mid,"push",i,leg,eta,z,g,expiry)
        if kind=="reply":
            i,j,leg,_,_=args
            mid=self._pending_ids.pop((i,j))
            self._pending_legs.discard((j,leg)); self._pending.pop((i,j),None)
            if self.leg[j]==leg and self.commitment[j]>=0:
                g,expiry=self.reports[j] or (-1,0.)
                self._receipt(mid,"pull",j,leg,self._public_eta(j,self.regime[j]),int(self.regime[j]),g,expiry,
                              reported_stationary=bool(self.muted[j] and self.immobile[j]>self.t))
            return
        return super()._handle(kind,args)
    def apply_single_agent(self,i,task,query):
        self._record("act",float(self.t),int(i),int(task),int(query))
        return super().apply_single_agent(i,task,query)
    def clear_gate(self,g,witness):
        # A real crossing supplies the free clearance confirmation.
        if not any(g in m for m in self.local): return
        self.clearances+=1
        for i in range(self.n_agents):
            self.broadcast[i].pop(g,None)
            if g in self.local[i]:
                del self.local[i][g]
                self._replan(i)

    def recovery_time(self,j): return self.immobile[j]

    def surgical_substitution(self,j):
        self.caught+=1
        task=int(self.commitment[j])
        missing=self.requirements[task]-self.arrived_traits[task]
        choices=[k for k in sorted(self._idle) if np.any((missing>0)&(self.skills[j]>0)&(self.skills[k]>0))]
        old_leg=int(self.leg[j])
        self._broadcast_pos[j]=self._estimated_public(j)
        self.position[j]=self._position(j).copy()
        self._on_grid[j]=False
        self._broadcast_time[j]=self.t
        self._unassign(j)
        self.leg[j]=old_leg+1
        self.status[j]="fault"
        self.evicted+=1
        self._schedule(self.recovery_time(j),"fault_clear",j,int(self.leg[j]))
        self._dirty=True
        if not choices:
            self._new_feedback(sorted(self._members[task]))
            return
        # A waiting coalition reserves the first available qualified replacement.
        k=min(choices,key=lambda x:self.world.distance_matrix([self._estimated_public(x)],[self.tasks[task]])[0,0]/self.speeds[x])
        self._travel(k,task)
        self.substitutions+=1
        self._dirty=True

    def surgical_mask(self,i,obs):
        avail=obs["query_mask"].copy()
        if self.pull_spent>=max(1,self.query_budget//4) or self.status[i]!="waiting" or self.silent==0:
            avail[1:]=False
            return avail
        task=self.commitment[i]
        a=obs["agent_feats"]
        # P(severe, muted, physically held | survival, no push) under a
        # factorized drive-fault prior and sender propensities from train data.
        p_sev=a[:,5]
        den=1.-(1.-self.silent)*self.q_fit[1]
        posterior=p_sev*self.silent*self.p_stall/max(den,1e-8)
        deficit=self.requirements[task]-self.arrived_traits[task]
        critical=np.any((self.skills>0)&(deficit>0),axis=1)
        avail[1:] &= (self.commitment==task)&(a[:,3]>=6)&(posterior>.035)&critical
        return avail

    def pull_choice(self,i,obs):
        if self.protocol=="pribi":
            choices=np.flatnonzero(self.surgical_mask(i,obs)[1:])
            if not len(choices): return 0
            a=obs["agent_feats"]
            return int(max(choices,key=lambda j:a[j,5]*a[j,6]))+1
        if self.protocol not in ("pull","bi") or self.status[i]!="waiting": return 0
        elig=np.flatnonzero(obs["query_mask"][1:])
        elig=[j for j in elig if self.commitment[j]==self.commitment[i]]
        if not elig: return 0
        a=obs["agent_feats"]
        if self.protocol=="pull": return int(max(elig,key=lambda j:a[j,3]))+1
        # Remaining lost coalition time, incorporating the non-push-conditioned survival posterior.
        score=lambda j:a[j,5]*a[j,6]
        best=max(elig,key=score)
        return int(best)+1 if score(best)>self.comm_latency+2 else 0
