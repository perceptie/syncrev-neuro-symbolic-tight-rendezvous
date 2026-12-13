"""SyncRev event simulator. Distances are metres, times are seconds.

reset constructs an instance; get_agent_obs(i) materializes one actor graph.
step(task_actions, query_actions) takes one integer token per agent (0=stay or
no query), returning (reward, done, info). task_ids maps positive task tokens
to stable zero-based IDs. Simultaneous proposals arbitrate in ascending robot
ID; rejected proposals stay. step_sequential reads the updated ledger between turns.
step(None) uses the deterministic ledger heuristic.
rollout() accelerates that same heuristic over epochs at which it would stay.
"""
from contextlib import contextmanager
from collections.abc import MutableMapping
import heapq
from numbers import Integral
import math
import numpy as np

from .belief import passive_adjusted_voi, survival_posterior
from .hgcm import HGCM, progress, recovery_target, release_order
from .maps import get_map
from .cosy import CHANNELS, add_cosy

TASK_FEATURES = ("token","x","y","duration","age","weight","open",
                 *(f"require_{i}" for i in range(5)),*(f"reserved_{i}" for i in range(5)))
AGENT_FEATURES = ("x","y","speed","overdue","age","severe","remaining","variance",
                  "voi","seen","queried","self","budget",*(f"skill_{i}" for i in range(5)), "time_remaining_fraction", "horizon_mode")
AT_FEATURES = ("travel","match","sync_gap","committed","completes_coalition","est_completion", *CHANNELS)
AA_FEATURES = ("co_coalition","skill_overlap","peer_severe","query_eligible")


def sequential_policy_epoch(envs, actor_logits, deterministic=True, rng=None):
    """Run one epoch in each environment, batching each turn and its receipt interventions."""
    rng = np.random.default_rng() if rng is None else rng
    turns = [e.begin_epoch(training=not deterministic,rng=rng) for e in envs]
    for k in range(max(map(len,turns),default=0)):
        obs,groups = [],[]
        for env,ids in zip(envs,turns):
            if k >= len(ids):
                continue
            i = ids[k]
            start = len(obs)
            obs.append(env.get_agent_obs(i))
            keys = list(env.reply_candidates(i))
            for key in keys:
                with env.without_reply(i,key):
                    obs.append(env.get_agent_obs(i))
            groups.append((env,i,start,keys))
        t,q = actor_logits(obs)
        for env,i,index,keys in groups:
            noise = 0. if deterministic else rng.gumbel(size=t[index].shape)
            ta = int(np.argmax(t[index]+noise))
            qa = int(np.argmax(q[index] if deterministic else q[index]+rng.gumbel(size=q[index].shape)))
            for offset,key in enumerate(keys,1):
                env.audit_choice(i,key,ta,int(np.argmax(t[index+offset]+noise)))
            env.apply_single_agent(i,ta,qa)
    return [env.finish_epoch() for env in envs]


class _ReplyKnowledge(MutableMapping):
    """Observer-private receipts, also indexable as a row for batch sensing."""
    def __init__(self, n):
        self.rows = np.zeros((n, n, 4))
        self.rows[:, :, 0] = -1

    def __getitem__(self, key):
        leg, eta, regime, stamp = self.rows[key]
        if leg < 0:
            raise KeyError(key)
        return int(leg), eta, int(regime), stamp

    def __setitem__(self, key, value):
        self.rows[key] = value

    def __delitem__(self, key):
        if self.rows[key][0] < 0:
            raise KeyError(key)
        self.rows[key][0] = -1

    def __len__(self):
        return np.count_nonzero(self.rows[:, :, 0] >= 0)

    def __iter__(self):
        return zip(*np.nonzero(self.rows[:, :, 0] >= 0))


class SyncRevEnv:
    def __init__(self, n_agents=15, n_tasks=30, family="MA-AT", mode="makespan",
                 layout="open", seed=0, *, p_disrupt=.45, rho_sev=.35,
                 mu_s=1/2.5, mu_l=1/20., delta_min=25., query_budget=8, comm_latency=1.,
                 view_radius=2., horizon=120., t_cap=5000., dt=2., size=None,
                 trace=False, cr=8., instance=None, entity_crn=True,
                 reply_noise_std=0., hide_regime_in_reply=False,
                 prior_rho_belief=None, k_open: int | None = None,
                 allow_substitution: bool = True, share_query_replies: bool = True, cosy=False, team_gate=None, reserve_graph=False, complete_feature=True, soft_stay_penalty=0., deadline=False, aligned_reward=None, open_divisor=None, **hgcm):
        if family not in ("SA-BT","SA-AT","MA-AT") or mode not in ("makespan","horizon"):
            raise ValueError("unknown family or mode")
        if n_agents<1 or n_tasks<1 or not 0<=p_disrupt<=1 or not 0<rho_sev<1:
            raise ValueError("invalid fleet, task count or disruption probability")
        if not 0 <= delta_min < np.inf or not 0 < mu_l < mu_s < np.inf or min(horizon,t_cap,dt)<=0 or min(query_budget,comm_latency,view_radius,cr)<0:
            raise ValueError("invalid time, budget, cost, range or rate")
        if reply_noise_std < 0:
            raise ValueError("reply_noise_std must be nonnegative")
        if prior_rho_belief is not None and not 0 < prior_rho_belief < 1:
            raise ValueError("prior_rho_belief must be in (0, 1)")
        self.n_agents,self.n_tasks,self.family,self.mode = n_agents,n_tasks,family,mode
        self.p_disrupt,self.rho_sev,self.mu_s,self.mu_l = p_disrupt,rho_sev,mu_s,mu_l
        if not 0 <= soft_stay_penalty < np.inf:
            raise ValueError("soft_stay_penalty must be finite and nonnegative")
        self.soft_stay_penalty = soft_stay_penalty
        self.cosy = cosy
        self.team_gate = team_gate
        self.reserve_graph = reserve_graph
        self.complete_feature = complete_feature
        self.deadline = deadline
        self.aligned_reward = cosy if aligned_reward is None else aligned_reward
        if cosy and mode == "horizon" and open_divisor is not None and k_open is None:
            k_open = max(3, round(n_agents/open_divisor))
        self.delta_min = delta_min
        self.prior_rho_belief = rho_sev if prior_rho_belief is None else float(prior_rho_belief)
        self.query_budget,self.comm_latency,self.view_radius = int(query_budget),comm_latency,view_radius
        self.horizon,self.t_cap,self.dt,self.cr = horizon,t_cap,dt,cr
        self.entity_crn = bool(entity_crn)
        self.share_query_replies = bool(share_query_replies)
        self.reply_noise_std = float(reply_noise_std)
        self.hide_regime_in_reply = bool(hide_regime_in_reply)
        self.world,self.trace_enabled = get_map(layout,size),trace
        self.gates = HGCM(n_agents=n_agents, k_open=k_open, allow_substitution=allow_substitution, **hgcm)
        self.instance = instance
        self._seed_base = 0
        self.reset(seed)

    def _instance(self):
        n,m,rng = self.n_agents,self.n_tasks,self.rng
        ns = min(5,n)
        traits = np.eye(5,dtype=int)[:ns]
        if self.family=="MA-AT":
            traits |= (rng.random((ns,5)) < .3).astype(int)
        species = np.arange(n)%ns
        depots = self.world.sample(rng,ns)
        skills = traits[species]
        team_cap = min(n,4)
        team_sizes = rng.integers(1,team_cap+1,m)
        # IID continuous random keys give a uniform ordered sample without replacement.
        teams = np.argsort(rng.random((m,n)),axis=1)[:,:team_cap]
        req = (skills[teams]*(np.arange(team_cap)<team_sizes[:,None])[:,:,None]).sum(axis=1)
        if self.family=="SA-BT":
            req = np.minimum(req,1)
        releases = np.zeros(m)
        if self.mode=="horizon":
            first = max(1,m//3)
            releases[first:] = np.sort(rng.uniform(.01*self.horizon,.9*self.horizon,m-first))
        return dict(skills=skills, depots=depots[species], speeds=rng.uniform(.85,1.35,ns)[species],
                    tasks=self.world.sample(rng,m), requirements=req, releases=releases,
                    durations=rng.uniform(1.,5.,m), weights=np.ones(m))

    def reset(self, seed=None, instance=None):
        if seed is not None or not hasattr(self,"rng"):
            self._seed_base = int(seed) if seed is not None else 0
            self.rng = np.random.default_rng(seed)
        self.gate_turn = None
        self.complete_stay_count = 0
        self.reserve_choices = dict(available_turns=0, available_stay=0, unavailable_turns=0,
                                    unavailable_stay=0, no_feasible_turns=0, no_feasible_stay=0)
        spec = self.instance if instance is None else instance
        spec = self._instance() if spec is None else spec
        n,m = self.n_agents,self.n_tasks
        for key,shape in (("skills",(n,5)),("requirements",(m,5)),("depots",(n,2)),
                          ("tasks",(m,2)),("durations",(m,)),("speeds",(n,)),
                          ("releases",(m,)),("weights",(m,))):
            default = np.zeros(m) if key=="releases" else np.ones(shape)
            if key not in spec and key not in ("weights","speeds","releases"):
                raise ValueError(f"missing {key}")
            a = np.asarray(spec.get(key,default))
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"invalid {key} shape or values")
            if key in ("skills","requirements") and (np.any(a<0) or np.any(a!=np.floor(a))):
                raise ValueError("traits must be nonnegative integers")
            setattr(self,key,a.astype(int if key in ("skills","requirements") else float))
        if (self.durations<=0).any() or (self.speeds<=0).any() or (self.releases<0).any() or (self.weights<0).any():
            raise ValueError("invalid instance durations, speeds, weights or releases")
        if self.mode=="makespan" and self.releases.any():
            raise ValueError("makespan instances require static release")
        if self.family=="SA-BT" and ((self.requirements>1).any() or (self.skills>1).any()):
            raise ValueError("BT requires binary skills and requirements")
        if self.family.startswith("SA") and ((self.skills>0).sum(axis=1)>1).any():
            raise ValueError("SA requires single-ability robots")
        if (self.requirements.sum(axis=1)==0).any() or (self.requirements>self.skills.sum(axis=0)).any():
            raise ValueError("task requirements must be positive and individually feasible")
        self.world.nodes(self.tasks)
        self.world.nodes(self.depots)
        self.t = 0.
        self.limit = self.t_cap if self.mode=="makespan" else self.horizon
        self.done = False
        self.status = np.full(n,"idle",dtype=object)
        self._idle = set(range(n))
        self.commitment = np.full(n,-1,int)
        self.leg = np.zeros(n,int)
        self.position = self.depots.copy()       # origin until arrival
        self._on_grid = np.all(abs(self.depots/self.world.grid-np.rint(self.depots/self.world.grid))<1e-10,axis=1)
        self._task_grid = np.all(abs(self.tasks/self.world.grid-np.rint(self.tasks/self.world.grid))<1e-10,axis=1)
        self._depot_grid = self._on_grid.copy()
        self.path = [None]*n
        self.cumulative = [None]*n
        self.depart = np.zeros(n)
        self.nominal = np.zeros(n)
        self.arrival = np.zeros(n)
        self.regime = np.full(n,-1,int)         # -1 clean, 0 transient, 1 severe
        self.revision_at = np.zeros(n)
        self.last_check = np.zeros(n)
        self.wait_start = np.zeros(n)
        self.revisions = np.zeros(n,int)
        self.feedback = np.zeros(n,int)
        self.fresh = np.zeros(n,bool)
        self._fresh_count = np.zeros(n,int)
        self.reserved = np.zeros((m,5),int)
        self.reliable_reserved = self.reserved.copy()
        # Public arrival acknowledgement for the current leg. It carries no ETA or regime.
        self.arrival_ack = np.zeros(n,bool)
        self.arrived_traits = np.zeros((m,5),int)
        self.count = np.zeros(m,int)
        self._members = [set() for _ in range(m)]
        self.released = self.releases==0
        self.finished = np.zeros(m,bool)
        self._skill_ids = [tuple(np.flatnonzero(row)) for row in self.skills]
        # A Python integer stores one bit per task. Intersecting these
        # per-skill indexes avoids scanning M rows per idle robot.
        self._deficits = [0]*5
        self._opened = 0
        self._ready = 0
        self.started = np.full(m,np.inf)
        for j in np.flatnonzero(self.released):
            self._index_task(int(j))
        self.completed_at = np.full(m,np.inf)
        self.task_waste = np.full(m,10.)
        self.cascade_reference = np.full(m,np.inf)
        self.cascade = np.zeros(m,bool)
        self.idle_robot_seconds = self.idle_clock = 0.
        self.wait_total = self.futile = 0.
        self.last_completion = 0.
        self.focus = -1
        self.budget = self.query_budget
        self.flips = 0
        self._pending = {}
        self._pending_legs = set()
        self._pending_ids = {}
        self.reply_audit = {}
        self._delivered = []
        self._epoch = None
        self._withheld = None
        self._spatial = None
        self._replied = {}
        self._knowledge = _ReplyKnowledge(n)  # (observer,peer) -> (leg, ETA, regime, timestamp)
        self._seen_leg = np.full((n,n),-1,int)
        self._seen_eta = np.zeros((n,n))
        self._seen_z = np.full((n,n),-2,int)
        self._seen_time = np.zeros((n,n))
        self._seen_pos = np.zeros((n,n,2))
        self._absent_leg = np.full((n,n),-1,int)
        self._absent_age = np.zeros((n,n))
        self._broadcast_pos = self.depots.copy()
        self._broadcast_time = np.zeros(n)
        self.events = []
        self._queue = []
        self._seq = 0
        self._dirty = True
        self._graph_geometry = None
        for j in np.flatnonzero(~self.released):
            self._schedule(self.releases[j],"release",int(j))
        if self.trace_enabled:
            self._log("reset",depots=self.depots.tolist(),tasks=self.tasks.tolist(),skills=self.skills.tolist(),
                      requirements=self.requirements.tolist(),releases=self.releases.tolist(),
                      speeds=self.speeds.tolist(),durations=self.durations.tolist(),weights=self.weights.tolist())
        return self

    @property
    def task_ids(self):
        return np.flatnonzero(self.released & ~self.finished)

    def _schedule(self,t,kind,*args):
        self._seq += 1
        heapq.heappush(self._queue,(float(t),self._seq,kind,args))

    def _log(self,kind,**fields):
        if self.trace_enabled:
            self.events.append(dict(time=float(self.t),kind=kind,**fields))

    def _position(self,i):
        if self.status[i] not in ("travel","returning"):
            return self.position[i]
        if self.t<=self.depart[i]+(self.arrival[i]-self.nominal[i]):
            return self.position[i]
        if self.path[i] is None:
            j = self.commitment[i]
            dest = self.tasks[j] if j>=0 else self.depots[i]
            self.path[i],self.cumulative[i] = self.world.trajectory(self.position[i],dest)
        cum,path = self.cumulative[i],self.path[i]
        # The stochastic delay is a stall at the start of the leg. This yields
        # the exact additive ETA law while the physical trajectory stays on path.
        s = cum[-1] - max(0.,self.arrival[i]-self.t)*self.speeds[i]
        if s<=0 or len(cum)==1:
            return path[0]
        if s>=cum[-1]:
            return path[-1]
        k = cum.searchsorted(s,side="right")-1
        return path[k]+(path[k+1]-path[k])*((s-cum[k])/(cum[k+1]-cum[k]))

    def _in_view(self,dx,dy):
        return dx*dx+dy*dy <= self.view_radius**2

    def _visible(self,i,j):
        if i==j or self.gates.oracle_full_info:
            return True
        x,y = self._position(i),self._position(j)
        return self._in_view(x[0]-y[0],x[1]-y[1])

    public_pending_queries = True

    def _query_ok(self,i,j,visible=None):
        return (i!=j and self.budget>0 and (i,j) not in self._pending and
                (not self.share_query_replies or not self.public_pending_queries or (j, self.leg[j]) not in self._pending_legs) and
                self.commitment[j]>=0 and not self.arrival_ack[j] and self.p_disrupt>0 and
                self.t>self.nominal[j] and not (self._visible(i,j) if visible is None else visible) and
                (self._knowledge.get((i,j),(-1,))[0]!=self.leg[j] or self._withheld == (i,j)) and
                self._seen_leg[i,j]!=self.leg[j])

    def _sensed_arrivals(self):
        return self.arrival

    def _sense_epoch(self):
        """Sample local sensors independently of which actors request graphs."""
        # Physics backends can enter or leave an assembly disk between decisions.
        arrived = (self.status=="waiting") | (self.status=="executing")
        changed = np.flatnonzero(arrived != self.arrival_ack)
        self.arrival_ack[:] = arrived
        for j in np.unique(self.commitment[changed]):
            if j >= 0:
                self._index_task(j)
        pos = self.position.copy()
        for j in np.flatnonzero((self.status=="travel") | (self.status=="returning")):
            pos[j] = self._position(j)
        dx = pos[:,0,None]-pos[:,0]
        dy = pos[:,1,None]-pos[:,1]
        visible = self._in_view(dx,dy)
        i,j = np.nonzero(visible & (self.commitment>=0))
        self._seen_leg[i,j] = self.leg[j]
        self._seen_eta[i,j] = self._sensed_arrivals()[j]
        self._seen_z[i,j] = self.regime[j]
        self._seen_time[i,j] = self.t
        self._seen_pos[i,j] = pos[j]
        # Seeing an empty destination is negative evidence, even when the
        # approaching peer itself remains outside the sensor radius.
        destinations = self.tasks[np.maximum(self.commitment,0)]
        dx = pos[:,None,0]-destinations[:,0]
        dy = pos[:,None,1]-destinations[:,1]
        i,j = np.nonzero(self._in_view(dx,dy) & ~visible &
                         (self.commitment>=0) & (self.t>self.nominal))
        self._absent_leg[i,j] = self.leg[j]
        self._absent_age[i,j] = self.t-self.nominal[j]

    def _new_feedback(self,agents):
        self.fresh[agents] = True
        self.feedback[agents] += 1
        self._fresh_count[agents] += 1

    def _can_leave(self,i):
        return self.gates.can_leave(self.status[i],self.arrival[i]-self.t,
                                    self.t-self.last_check[i],self.fresh[i])

    def _stop_wait(self,i,futile=False):
        if self.status[i]=="waiting":
            spent = self.t-self.wait_start[i]
            self.wait_total += spent
            if futile:
                self.futile += spent

    def _index_task(self,j):
        bit = 1 << int(j)
        active = self.released[j] and not self.finished[j]
        if active and self.count[j]:
            self._opened |= bit
        else:
            self._opened &= ~bit
        reserved = self.reliable_reserved[j]
        reserved[:] = self.reserved[j]
        if self.gates.allow_substitution and active and np.isinf(self.started[j]):
            for i in self._members[j]:
                if not self.arrival_ack[i] and self.t > self.nominal[i]:
                    reserved -= self.skills[i]
        required = self.requirements[j]
        covered = bool(active)
        for k in range(5):
            if active and required[k]>reserved[k]:
                covered = False
                self._deficits[k] |= bit
            else:
                self._deficits[k] &= ~bit
        if covered:
            self._ready |= bit
        else:
            self._ready &= ~bit

    def _greedy_target(self,i):
        candidates = 0
        for k in self._skill_ids[i]:
            candidates |= self._deficits[k]
        opened = candidates & self._opened
        if opened:
            candidates = opened
        elif self.gates.use_open_cap and self._opened.bit_count()>=self.gates.k_open:
            return -1
        return (candidates & -candidates).bit_length()-1

    def _ledger_eta(self,m,exclude=-1):
        ids = np.flatnonzero(self.commitment==m)
        ids = ids[ids!=exclude]
        if not len(ids):
            return np.inf
        order = ids[np.argsort(self.arrival[ids],kind="stable")]
        enough = np.all(np.cumsum(self.skills[order],axis=0)>=self.requirements[m],axis=1)
        return max(self.t,float(self.arrival[order[enough][0]])) if enough.any() else np.inf

    def _unassign(self,i):
        j = self.commitment[i]
        if j>=0:
            self.count[j] -= 1
            self._members[j].remove(i)
            self.reserved[j] -= self.skills[i]
            if not self.finished[j]:
                self._index_task(j)
            if self.status[i] in ("waiting","executing"):
                self.arrived_traits[j] -= self.skills[i]
        self.commitment[i] = -1

    def _integrate_idle(self):
        self.idle_robot_seconds += (self.t-self.idle_clock)*len(self._idle)
        self.idle_clock = self.t

    def _travel(self,i,j):
        self._integrate_idle()
        old = int(self.commitment[i])
        # Public message has only intent, nominal ETA and timestamp. A revised
        # leg's hidden current position is never published as its new origin.
        if old>=0:
            self._broadcast_pos[i] = self._estimated_public(i)
            if self.status[i]=="travel":
                self._on_grid[i] = False
                self.position[i] = self._position(i)
            if self.count[old]>1 and (self.reserved[old]>=self.requirements[old]).all():
                baseline = self._ledger_eta(old)
                if self._ledger_eta(old,i)>baseline:
                    self.cascade_reference[old] = min(self.cascade_reference[old],baseline)
            self._stop_wait(i,True)
            self._unassign(i)
            self.revisions[i] += 1
            self._log("revise",agent=i,old=old,task=j)
        self.leg[i] += 1
        self.arrival_ack[i] = False
        self._idle.discard(i)
        self.depart[i] = self.revision_at[i] = self.last_check[i] = self.t
        self._broadcast_time[i] = self.t
        self.commitment[i] = j
        dest = self.tasks[j] if j>=0 else self.depots[i]
        if j>=0:
            self.reserved[j] += self.skills[i]
            self.count[j] += 1
            self._members[j].add(i)
        if (not self.trace_enabled and self.world.layout=="open" and self._on_grid[i]
                and (self._task_grid[j] if j>=0 else self._depot_grid[i])):
            dx = abs(dest[0]-self.position[i,0])
            dy = abs(dest[1]-self.position[i,1])
            length = max(dx,dy)+(math.sqrt(2)-1)*min(dx,dy)
            path = cum = None
        else:
            path,cum = self.world.trajectory(self.position[i],dest)
            length = cum[-1]
        self.path[i],self.cumulative[i] = path,cum
        self.nominal[i] = self.t+length/self.speeds[i]
        z,delay = -1,0.
        if j>=0 and self.p_disrupt > 0:
            if self.entity_crn and isinstance(self.rng, np.random.Generator):
                leg_rng = np.random.default_rng([abs(self._seed_base) + 1, int(i) + 1, int(self.leg[i]) + 1, 7919])
            else:
                leg_rng = self.rng
            if leg_rng.random()<self.p_disrupt:
                z = int(leg_rng.random()<self.rho_sev)
                delay = (self.delta_min + leg_rng.exponential(1/self.mu_l) if z
                         else leg_rng.exponential(1/self.mu_s))
        self.regime[i],self.arrival[i] = z,self.nominal[i]+delay
        self.status[i] = "travel" if j>=0 else "returning"
        self._schedule(self.arrival[i],"arrive",i,self.leg[i])
        if j>=0:
            self._index_task(j)
            if self.gates.allow_substitution:
                self._schedule(np.nextafter(self.nominal[i], np.inf),"nominal_passed",i,self.leg[i])
        if j>=0 and self.p_disrupt:
            self._schedule(self.nominal[i]+self.gates.epsilon,"overdue",i,self.leg[i])
        if self.trace_enabled:
            self._log("commit" if j>=0 else "return",agent=i,task=j,nominal=float(self.nominal[i]),
                      eta=float(self.arrival[i]),regime=int(z),waypoints=path.tolist(),forced=self.focus>=0)

    def _estimated_public(self,i):
        j = self.commitment[i]
        if j<0:
            return self._broadcast_pos[i].copy()
        start = self._broadcast_pos[i]
        if self.t>=self.nominal[i]:
            return self.tasks[j].copy()
        if self.t<=self._broadcast_time[i]:
            return start.copy()
        path,cum = self.world.trajectory(start,self.tasks[j])
        s = cum[-1]*(self.t-self._broadcast_time[i])/(self.nominal[i]-self._broadcast_time[i])
        k = min(len(cum)-2,cum.searchsorted(s,side="right")-1)
        if k<0:
            return path[0].copy()
        return path[k]+(path[k+1]-path[k])*(s-cum[k])/(cum[k+1]-cum[k])

    def _handle(self,kind,args):
        self._integrate_idle()
        if kind=="release":
            j, = args
            self.released[j] = True
            self._index_task(j)
            self._new_feedback(slice(None))
            self._dirty = True
            self._log("release",task=j)
            return
        if kind=="reply":
            i,j,leg,pre,owner_leg = args
            query_id = self._pending_ids.pop((i,j))
            self._pending_legs.discard((j,leg))
            self._pending.pop((i,j),None)
            if leg==self.leg[j] and self.commitment[j]>=0:
                rep_eta = float(self.arrival[j])
                if self.reply_noise_std > 0:
                    rep_rng = np.random.default_rng([abs(self._seed_base) + 17, int(i) + 1, int(j) + 1, int(leg) + 1])
                    rep_eta = max(self.t, rep_eta + float(rep_rng.normal(0., self.reply_noise_std)))
                if self.hide_regime_in_reply:
                    # Infer regime purely from reported residual ETA vs geometric threshold
                    rem_est = max(0., rep_eta - self.t)
                    thresh = math.log(self.mu_s / self.mu_l) / (self.mu_s - self.mu_l)
                    rep_z = int(rem_est >= thresh)
                else:
                    rep_z = int(self.regime[j])
                recipients = range(self.n_agents) if self.share_query_replies else (i,)
                for observer in recipients:
                    self._knowledge[observer,j] = (leg,rep_eta,rep_z,self.t)
                # Only coalition members and the requester receive a revision wake-up.
                notified = sorted(({i} | self._members[self.commitment[j]]) if self.share_query_replies else {i})
                notified = [k for k in notified if k != j]
                self._new_feedback(notified)
                record = self.reply_audit[query_id]
                record.update(delivered=self.t, notified=notified)
                if self._epoch is not None and self.comm_latency == 0:
                    # Earlier turns, including the requester, first get a chance
                    # to act on this same-time reply in the following epoch.
                    e = self._epoch
                    record["deferred"] = sorted(set(range(self.n_agents))-set(e["order"][e["cursor"]+1:]))
                self._delivered.append(query_id)
                self._replied.setdefault(i,[]).append((pre,self.t,owner_leg))
                self._log("reply",agent=i,peer=j,regime=rep_z,eta=rep_eta)
            return
        if kind=="finish":
            j, = args
            self.finished[j] = True
            self._index_task(j)
            self.completed_at[j] = self.t
            self.last_completion = self.t
            if self.focus==j:
                self.focus = -1
            for i in sorted(self._members[j]):
                if self.status[i]=="travel":
                    self._on_grid[i] = False
                    self.position[i] = self._position(i)
                    self._broadcast_pos[i] = self._estimated_public(i)
                else:
                    self._broadcast_pos[i] = self.tasks[j]
                self._broadcast_time[i] = self.t
                if self.status[i]=="waiting":
                    self._stop_wait(i,True)
                self.commitment[i] = -1
                self.status[i] = "idle"
                self._idle.add(i)
                self.leg[i] += 1
                self.regime[i] = -1
            self._members[j].clear()
            self.count[j] = 0
            self.reserved[j].fill(0)
            self.arrived_traits[j].fill(0)
            self._log("complete",task=j)
            if self.mode=="makespan" and self.finished.all():
                for i in range(self.n_agents):
                    self._travel(i,-1)
            self._dirty = True
            return
        i,leg = args
        if self.leg[i]!=leg or self.commitment[i]<0 and kind in ("overdue","nominal_passed"):
            return
        if kind=="nominal_passed":
            if not self.arrival_ack[i]:
                self._index_task(self.commitment[i])
                self._dirty = True
            return
        if kind=="overdue":
            # Nominal crossing of an announced peer ETA is public; a locally
            # observed arrival or an already answered query suppresses the alarm.
            if self.commitment[i]>=0:
                for observer in self._members[self.commitment[i]]:
                    if observer!=i and not self.arrival_ack[i]:
                        self._new_feedback(observer)
            return
        j = self.commitment[i]
        self.position[i] = self.tasks[j] if j>=0 else self.depots[i]
        self._on_grid[i] = self._task_grid[j] if j>=0 else self._depot_grid[i]
        if j<0:
            self.status[i] = "home"
            if self._returned():
                self.done = True
            return
        self.status[i] = "waiting"
        self.arrival_ack[i] = True
        self._index_task(j)
        self.wait_start[i] = self.t
        self.arrived_traits[j] += self.skills[i]
        self._log("arrive",agent=int(i),task=int(j))
        if np.isinf(self.started[j]) and (self.arrived_traits[j]>=self.requirements[j]).all():
            # Include all arrivals at this timestamp before choosing the crew.
            self._schedule(self.t,"start",int(j))

    def _start(self,j):
        self._integrate_idle()
        if np.isfinite(self.started[j]):
            return
        crew = [i for i in sorted(self._members[j]) if self.status[i]=="waiting"]
        self.started[j] = self.t
        if self.t>self.cascade_reference[j]+1e-10 and np.any(self.wait_start[crew]<self.t):
            self.cascade[j] = True
        for i in crew:
            self._stop_wait(i)
        self.status[crew] = "executing"
        for i in sorted(self._members[j].difference(crew)):
            if self.status[i] == "travel":
                self.position[i] = self._position(i).copy()
                self._on_grid[i] = False
                self._broadcast_pos[i] = self._estimated_public(i)
                self._broadcast_time[i] = self.t
                self._unassign(i)
                self.leg[i] += 1
                self.regime[i] = -1
                self.status[i] = "idle"
                self._idle.add(i)
                self._new_feedback(i)
                self._dirty = True
                self._log("substitute_release",agent=int(i),task=int(j))
        self._index_task(j)
        total = self.arrived_traits[j]
        self.task_waste[j] = abs(total-self.requirements[j]).sum()/self.requirements[j].sum()
        self._schedule(self.t+self.durations[j],"finish",j)
        self._log("start",task=j,crew=crew)

    def _advance(self,end,break_for_dispatch=False):
        self._graph_geometry = self._spatial = None
        next_tick = self.t+self.dt
        while self._queue and self._queue[0][0]<=end:
            self.t,_,kind,args = heapq.heappop(self._queue)
            if kind=="start":
                self._start(*args)
            else:
                self._handle(kind,args)
            if self.done:
                return
            if break_for_dispatch and self._dirty:
                tick = max(next_tick,math.ceil(self.t/self.dt-1e-12)*self.dt)
                end = min(end,tick)
        self.t = float(end)
        if self.t>=self.limit:
            self.done = True

    def _recover(self,ids):
        if (not self.gates.use_open_cap or not self.gates.allow_revision or self.focus>=0
                or not len(ids)):
            return
        # All quantities used for issuing the public recovery reservation are
        # on the intention ledger. Do not consult privately known arrival times.
        saturated = self._opened.bit_count()>=self.gates.k_open
        stalled = False
        if saturated and not self._ready:
            stalled = not any(self._deficits[k] & self._opened for i in self._idle for k in self._skill_ids[i])
        if stalled or self.t-self.last_completion>=self.gates.recovery_after:
            self.focus = recovery_target(ids,self.requirements,self.reserved,self.count)
            self._log("recovery",task=self.focus,cause="cap" if stalled else "deadline")

    def _recovery_candidates(self):
        return np.arange(self.n_agents)

    def _dispatch(self,actions,queries):
        self._graph_geometry = None
        ids = self.task_ids
        self._recover(ids)
        focus = self.focus
        if focus>=0 and self._ready & (1 << focus):
            order = ()
        elif focus>=0:
            score = progress(self.requirements,self.reserved)
            order = release_order(self._recovery_candidates(),self.commitment,score)
        elif actions is None:
            order = sorted(self._idle)
        else:
            order = range(self.n_agents)
        changed = np.zeros(self.n_agents,bool)
        previous_leg = self.leg.copy() if self._replied else None
        for i in order:
            if i not in self._idle and not self._can_leave(i):
                continue
            old = self.commitment[i]
            if focus>=0:
                if old==focus or not np.any((self.requirements[focus]>self.reliable_reserved[focus]) & (self.skills[i]>0)):
                    continue
                # Forced transfers never borrow an override from the fallback.
                if old>=0 and self.gates.use_hgcm_hysteresis and self.t-self.revision_at[i]<self.gates.tau_dwell:
                    continue
                j = focus
            elif actions is not None:
                slot = actions[i]
                if self.team_gate is None and i in self._idle:
                    self.get_agent_obs(i)
                    available = self.gate_turn[2]
                    self.reserve_choices['available_turns'] += int(available)
                    self.reserve_choices['available_stay'] += int(available and slot == 0)
                    self.complete_stay_count += int(available and slot == 0)
                if slot==0 or ids[slot-1]==old:
                    self.last_check[i] = self.t
                    continue
                j = ids[slot-1]
                if j==old or not np.any((self.requirements[j]>self.reliable_reserved[j]) & (self.skills[i]>0)):
                    continue
                if (self.gates.use_open_cap and self.count[j]==0 and
                    np.count_nonzero(self.count)>=self.gates.k_open and
                    not (old>=0 and self.count[old]==1)):
                    continue
            else:
                if old>=0 or not len(ids):
                    continue
                j = self._greedy_target(i)
                if j<0:
                    continue
            self._travel(int(i),int(j))
            self._graph_geometry = self._spatial = None
            changed[i] = old>=0
        # A query is paired with the stay/revise action submitted at this epoch.
        # At most one reply per agent is attributed to a subsequent decision.
        for i,records in self._replied.items():
            recent = [(pre,t) for pre,t,leg in records if self.t-t <= self.dt+1e-10
                      and previous_leg[i]==leg and focus<0 and self.commitment[i]>=0]
            if recent and bool(changed[i])!=recent[-1][0]:
                self.flips += 1
                self._log("decision_flip",agent=int(i))
        self._replied.clear()
        if queries is not None:
            self._send_queries(queries,changed)
        self.fresh.fill(False)
        self._fresh_count.fill(0)
        self._dirty = False

    def _send_queries(self,queries,pre_revise):
        for i in np.flatnonzero(queries):
            j = int(queries[i])-1
            if self._query_ok(i,j):
                self._send_one(int(i),j,bool(pre_revise[i]))

    def _send_one(self,i,j,revised):
        self.budget -= 1
        query_id = self.query_budget-self.budget
        self._pending[i,j] = self.t+self.comm_latency
        self._pending_legs.add((j,self.leg[j]))
        self.reply_audit[query_id] = dict(id=query_id, requester=i, peer=j, leg=int(self.leg[j]),
                                          task=int(self.commitment[j]), sent=self.t, delivered=None,
                                          comparisons=0, flips=[])
        self._pending_ids[i,j] = query_id
        args = (i,j,self.leg[j],revised,self.leg[i])
        if self.comm_latency == 0 and self._epoch is not None:
            self._handle("reply",args)
        else:
            self._schedule(self.t+self.comm_latency,"reply",*args)
        self._log("query",agent=i,peer=j)
        return query_id

    def request_queries(self,query_actions,pre_revise=None):
        """Query phase before a task decision; zero-latency replies are immediately readable.

        pre_revise is the optional per-agent no-reply binary decision. A two-phase
        policy can compare that choice to its next post-reply task action.
        """
        if self.done:
            raise RuntimeError("episode ended; call reset")
        q = np.asarray(query_actions)
        if q.shape!=(self.n_agents,) or q.dtype.kind not in "iu" or np.any((q<0)|(q>self.n_agents)):
            raise ValueError("invalid query tokens")
        pre = np.zeros(self.n_agents,bool) if pre_revise is None else np.asarray(pre_revise,bool)
        if pre.shape!=(self.n_agents,):
            raise ValueError("one pre-query choice per agent required")
        self._send_queries(q,pre)
        self._advance(self.t)

    def begin_epoch(self, *, training=False, rng=None):
        """Freeze the turn order; read each observation only when its turn arrives."""
        if self.done or self._epoch is not None:
            raise RuntimeError("episode ended or epoch already open")
        self.complete_stay_count = 0
        ids = self.task_ids
        self._recover(ids)
        active = self.decision_agents() if self.focus < 0 else []
        idle = [i for i in active if i in self._idle]
        committed = [i for i in active if i not in self._idle]
        if training:
            rng = self.rng if rng is None else rng
            rng.shuffle(idle)
            rng.shuffle(committed)
        order = idle+committed
        self._graph_geometry = self._spatial = None
        self._epoch = dict(order=order, cursor=0, ids=ids, time=self.t,
                           weight=float(self.weights[self.finished].sum()))
        if self.trace_enabled:
            self._epoch["actions"] = []
        return order.copy()

    def reply_candidates(self,i):
        """Individual receipts that could affect this actor on this physical ledger."""
        for key in self._delivered:
            r = self.reply_audit[key]
            if "next_observers" in r and i not in r["next_observers"]:
                continue
            peer, task = r["peer"], r["task"]
            if self.leg[peer] != r["leg"] or self.finished[task]:
                continue
            if i != r["requester"] and (not self.share_query_replies or
                    (self.commitment[i] != task and i not in self._idle)):
                continue
            if self._knowledge.get((i,peer),(-1,))[0] == r["leg"] and i != peer:
                yield key

    @contextmanager
    def without_reply(self,i,key):
        """Withhold only this receipt, retaining sensing, budget and preceding turns."""
        r = self.reply_audit[key]
        fresh, previous = self.fresh[i], self._withheld
        self._withheld = (i,r["peer"])
        if i in r["notified"] and self._fresh_count[i] == 1:
            self.fresh[i] = False
        try:
            yield
        finally:
            self.fresh[i], self._withheld = fresh, previous

    def commitment_for(self,i,token):
        return int(self._epoch["ids"][token-1]) if token else int(self.commitment[i])

    def audit_choice(self,i,key,factual,alternative):
        """Count a receipt once even if multiple relevant agents change assignments."""
        r = self.reply_audit[key]
        a,b = self.commitment_for(i,factual),self.commitment_for(i,alternative)
        r["comparisons"] += 1
        related = i == r["requester"] or r["task"] in (self.commitment[i],a,b)
        if related and a != b:
            if not r["flips"]:
                self.flips += 1
            r["flips"].append(dict(agent=int(i), factual=a, without=b, time=self.t))
            self._log("decision_flip",agent=int(i),query_id=key)
            return True
        return False

    def apply_single_agent(self,agent_id,task_action,query_action):
        e = self._epoch
        if (not isinstance(agent_id,Integral) or e is None or e["cursor"] >= len(e["order"])
                or e["order"][e["cursor"]] != agent_id):
            raise ValueError("actions must follow begin_epoch order")
        i = agent_id
        if (not isinstance(task_action,Integral) or not 0 <= task_action <= len(e["ids"]) or
                not isinstance(query_action,Integral) or not 0 <= query_action <= self.n_agents):
            raise ValueError("out-of-range scalar action")
        if i in self._idle and self.focus < 0:
            if self.gate_turn is None or self.gate_turn[:2] != (self.t,i):
                self.get_agent_obs(i)
            _, _, available, eligible, legal = self.gate_turn
            if self.team_gate is None:
                self.complete_stay_count += int(available and task_action == 0)
            else:
                assert legal[task_action], (self.team_gate, self.t, i, task_action)
            category = "available" if available else "unavailable" if eligible else "no_feasible"
            self.reserve_choices[category + "_turns"] += 1
            self.reserve_choices[category + "_stay"] += int(task_action == 0)
            self.gate_turn = None
        old = self.commitment[i]
        j = self.commitment_for(i,task_action)
        if j != old:
            if not self._can_leave(i) or not np.any((self.requirements[j] > self.reliable_reserved[j]) & (self.skills[i]>0)):
                raise ValueError("task no longer eligible")
            if (self.gates.use_open_cap and self.count[j]==0 and self._opened.bit_count()>=self.gates.k_open
                    and not (old>=0 and self.count[old]==1)):
                raise ValueError("task exceeds open cap")
        # Query eligibility and both actions refer to the same pre-turn observation.
        sent = None
        if query_action:
            peer = int(query_action)-1
            if not self._query_ok(i,peer):
                raise ValueError(f"query no longer eligible: seed={self._seed_base}, t={self.t}, "
                                 f"observer={i}, peer={peer}, budget={self.budget}, "
                                 f"visible={self._visible(i,peer)}, "
                                 f"mask={self.get_agent_obs(i)['query_mask'][query_action]}")
            sent = self._send_one(i,peer,j!=old and old>=0)
        if j != old:
            self._travel(i,j)
            self._graph_geometry = None
            if self._spatial is not None and self.nominal[i] == self.t:
                # A zero-length revision may change the publicly estimated origin.
                _,public,_,dist,rows = self._spatial
                point = tuple(self._estimated_public(i))
                if point != tuple(public[i]):
                    if point not in rows:
                        rows[point] = self.world.distance_matrix([point],self.tasks[e["ids"]])[0]
                    public[i],dist[0,i] = point,rows[point]/self.speeds[i]
        else:
            self.last_check[i] = self.t
        e["cursor"] += 1
        if self.trace_enabled:
            e["actions"].append((int(i),int(task_action),int(query_action)))
        return sent

    def finish_epoch(self):
        e = self._epoch
        if e is None or e["cursor"] != len(e["order"]):
            raise RuntimeError("all deciding turns must run before finish_epoch")
        self._epoch = None
        self._replied.clear()
        next_receipts = []
        for key in self._delivered:
            record = self.reply_audit[key]
            if "deferred" in record:
                record["next_observers"] = record.pop("deferred")
                next_receipts.append(key)
        self._delivered = next_receipts
        if self.focus >= 0:
            self._dispatch(None,None)
        self.fresh.fill(False)
        self._fresh_count.fill(0)
        for key in next_receipts:
            record = self.reply_audit[key]
            for i in set(record["next_observers"]).intersection(record["notified"]):
                self.fresh[i] = True
                self._fresh_count[i] += 1
        self._dirty = False
        self._advance(min(self.limit,self.t+self.dt))
        self._sense_epoch()
        if not self.done:
            self._recover(self.task_ids)
        if self.trace_enabled:
            self._log("epoch",ordered_actions=e["actions"])
        reward = e["time"]-self.t if self.mode=="makespan" else float(self.weights[self.finished].sum()-e["weight"])
        return reward,self.done,self.metrics()

    def step_sequential(self,agent_policy_fn):
        """Deterministic policies support same-turn, leave-one-reply-out replay."""
        decide = getattr(agent_policy_fn,"decide_agent",None) or getattr(agent_policy_fn,"act_agent",agent_policy_fn)
        for i in self.begin_epoch():
            t,q = decide(self,i)
            for key in self.reply_candidates(i):
                with self.without_reply(i,key):
                    alt,_ = decide(self,i)
                self.audit_choice(i,key,t,alt)
            self.apply_single_agent(i,t,q)
        return self.finish_epoch()

    def rollout_sequential(self,agent_policy_fn):
        while not self.done:
            self.step_sequential(agent_policy_fn)
        return self.metrics()

    def step(self,task_actions=None,query_actions=None):
        if self.done:
            raise RuntimeError("episode ended; call reset")
        k = len(self.task_ids)
        for a,upper in ((task_actions,k),(query_actions,self.n_agents)):
            if a is not None:
                arr = np.asarray(a)
                if arr.shape!=(self.n_agents,) or arr.dtype.kind not in "iu" or np.any((arr<0)|(arr>upper)):
                    raise ValueError("action must contain one in-range integer token per agent")
        self.complete_stay_count = 0
        before,t0 = int(self.finished.sum()),self.t
        weight = self.weights[self.finished].sum()
        self._delivered.clear()
        self._dispatch(task_actions,query_actions)
        self._advance(min(self.limit,self.t+self.dt))
        self._sense_epoch()
        if not self.done:
            self._recover(self.task_ids)
        if self.trace_enabled:
            self._log("epoch",completed=int(self.finished.sum())-before,
                      task_actions=None if task_actions is None else np.asarray(task_actions).tolist(),
                      query_actions=None if query_actions is None else np.asarray(query_actions).tolist())
        reward = -(self.t-t0) if self.mode=="makespan" else float(self.weights[self.finished].sum()-weight)
        return reward,self.done,self.metrics()

    def rollout(self,policy=None):
        """Run to termination. A policy(env) returns (task_tokens, query_tokens)."""
        if policy is not None or self.trace_enabled:
            while not self.done:
                self.step(*(policy(self) if policy else (None,None)))
        else:
            while not self.done:
                check_cap = False
                if self._dirty or self.focus>=0:
                    self._dispatch(None,None)
                    if self.focus<0 and self.gates.use_open_cap and self.gates.allow_revision:
                        check_cap = self._opened.bit_count()>=self.gates.k_open and not self._ready
                boundary = self.limit
                if check_cap:
                    boundary = min(boundary,self.t+self.dt)
                if self.focus<0 and self.gates.use_open_cap and self.gates.allow_revision:
                    deadline = self.last_completion+self.gates.recovery_after
                    if deadline>self.t:
                        boundary = min(boundary,deadline)
                    elif len(self.task_ids):
                        self._dirty = True
                        continue
                if self.focus>=0 and not self._ready & (1 << self.focus):
                    # A donor may become transferable at the next decision epoch.
                    boundary = min(boundary,self.t+self.dt)
                epoch = max(self.t+self.dt,math.ceil(boundary/self.dt-1e-12)*self.dt)
                self._advance(min(self.limit,epoch),break_for_dispatch=True)
                if check_cap or self.t>=self.last_completion+self.gates.recovery_after:
                    self._dirty = True
        return self.metrics()

    def _returned(self):
        return bool(np.all(self.status=="home"))

    def metrics(self):
        waiting = self.status=="waiting"
        accrued = np.sum(self.t-self.wait_start[waiting])
        deadlock = self._structural_deadlock() if self.done else False
        unresolved = self.commitment[waiting & (self.wait_start<self.t)]
        delayed = self.cascade.copy()
        delayed[unresolved] |= self.t>self.cascade_reference[unresolved]+1e-10
        return dict(reserve_choices=self.reserve_choices.copy(),idle_pct=100*(self.idle_robot_seconds+(self.t-self.idle_clock)*len(self._idle))/max(1e-12,self.t*self.n_agents),success=bool(self.finished.all() and self._returned())
                    if self.mode=="makespan" else bool(self.done and not deadlock),
                    deadlock=deadlock,timeout=bool(self.done and self.mode=="makespan" and not self._returned()),
                    makespan=self.t,completed_tasks=int(self.finished.sum()),total_tasks=self.n_tasks,
                    weighted_throughput=float(self.weights[self.finished].sum()),
                    awt=float((self.wait_total+accrued)/self.n_agents),awar=float(self.task_waste.mean()),
                    queries_used=self.query_budget-self.budget,decision_flips=self.flips,
                    revisions_count=int(self.revisions.sum()),
                    futile_wait_time=float(self.futile+(accrued if self.done else 0.)),
                    cascade_disruptions=int(delayed.sum()),
                    mean_task_latency=float((self.completed_at[self.finished]-self.releases[self.finished]).mean())
                    if self.finished.any() else 0.,recovery_active=self.focus>=0)

    def _structural_deadlock(self):
        ids = self.task_ids
        if (not len(ids) or np.any(~self.released) or
                np.isin(self.status,("travel","executing","returning")).any()):
            return False
        if self.gates.use_open_cap and self.gates.allow_revision:
            return False  # the finite recovery deadline supplies an enabled transition
        local = {j:k for k,j in enumerate(ids)}
        for i,old in enumerate(self.commitment):
            mask = self.gates.task_mask(self.skills[i],self.requirements[ids],self.reliable_reserved[ids],
                                        self.count[ids],local.get(old,-1),old<0 or self.gates.allow_revision)
            if old>=0:
                mask[local[old]+1] = False
            if mask[1:].any():
                return False
        return True

    def get_privileged_state(self):
        travel = (self.status=="travel") | (self.status=="returning")
        exec_left = np.zeros(self.n_agents)
        executing = self.status=="executing"
        work = self.commitment[executing]
        exec_left[executing] = self.started[work]+self.durations[work]-self.t
        return dict(time=self.t,positions=np.stack([self._position(i) for i in range(self.n_agents)]),
                    regimes=self.regime.copy(),remaining_travel=np.where(travel,np.maximum(0.,self.arrival-self.t),0.),
                    remaining_execution=exec_left,status=self.status.copy(),commitment=self.commitment.copy(),
                    task_positions=self.tasks.copy(),requirements=self.requirements.copy(),skills=self.skills.copy(),
                    released=self.released.copy(),finished=self.finished.copy(),remaining_budget=self.budget)

    def _epoch_geometry(self):
        ids = self.task_ids
        if self._spatial is None or self._epoch is None:
            self._spatial = self._spatial_geometry(ids)
        true_pos, public_pos, visible, base_travel, distance_rows = self._spatial
        return self._ledger_geometry(ids, true_pos, public_pos, visible, base_travel, distance_rows)

    def _spatial_geometry(self,ids):
        n, m = self.n_agents, len(ids)
        true_pos = np.stack([self._position(j) for j in range(n)])
        public_pos = np.stack([self._estimated_public(j) for j in range(n)])
        dx = true_pos[:, None, 0] - true_pos[:, 0]
        dy = true_pos[:, None, 1] - true_pos[:, 1]
        visible = self._in_view(dx,dy)
        if self.gates.oracle_full_info:
            visible[:] = True
        coords = np.concatenate((public_pos,true_pos))
        points = list(dict.fromkeys(map(tuple,coords)))
        rows = dict(zip(points,self.world.distance_matrix(points,self.tasks[ids]))) if m else {}
        travel = (np.stack([rows[tuple(p)] for p in coords]).reshape(2,n,m)/self.speeds[None,:,None]
                  if m else np.empty((2,n,0)))
        return true_pos,public_pos,visible,travel,rows

    def _belief_travel(self, i, pos, ids, travel):
        return travel

    def _ledger_geometry(self,ids,true_pos,public_pos,visible,base_travel,distance_rows):
        n, m = self.n_agents, len(ids)
        task = np.zeros((m+1, len(TASK_FEATURES)), np.float32)
        task[0, 0] = 1
        task[1:] = np.column_stack((np.zeros(m), self.tasks[ids], self.durations[ids],
                                    self.t-self.releases[ids], self.weights[ids], self.count[ids]>0,
                                    self.requirements[ids], self.reserved[ids]))
        aa = np.empty((n, n, len(AA_FEATURES)), np.float32)
        aa[:, :, 0] = (self.commitment[:, None] == self.commitment) & (self.commitment >= 0)
        aa[:, :, 1] = np.minimum(self.skills[:, None], self.skills[None, :]).sum(axis=2)
        req, reserved = self.requirements[ids], self.reliable_reserved[ids]
        rem_sub = np.maximum(0, req-reserved)
        match = np.minimum(self.skills[:, None], rem_sub).sum(axis=2)/np.maximum(1, rem_sub.sum(axis=1))
        committed = self.commitment[:, None] == ids
        active_leg = self.commitment>=0
        overdue = np.where(active_leg & ~self.arrival_ack,np.maximum(0.,self.t-self.nominal),0.)
        confirmed = overdue > 0
        belief_age = overdue if self.gates.use_bayesian_belief else np.zeros(n)
        p, delay_mean, var = survival_posterior(belief_age,self.prior_rho_belief,
                                                self.mu_s,self.mu_l,self.delta_min)
        prior = np.where(confirmed,1.,self.p_disrupt)*active_leg
        var = prior*var + prior*(1-prior)*delay_mean**2
        mean = prior*delay_mean + np.maximum(0.,self.nominal-self.t)*active_leg
        voi = prior*passive_adjusted_voi(p,None,None,self.cr,self.comm_latency,self.mu_s,
                                        self.mu_l,delta_min=self.delta_min,age=belief_age)
        p = p*prior
        return dict(active_leg=active_leg, overdue=overdue, p=p, mean=mean, var=var, voi=voi,
                    ids=ids, local={j:k for k,j in enumerate(ids)}, true_pos=true_pos, public_pos=public_pos,
                    visible=visible, task=task, aa=aa, req=req, reserved=reserved, count=self.count[ids],
                    completes=rem_sub.any(axis=1) & np.all(self.skills[:,None] >= rem_sub,axis=2), match=match, committed=committed, base_travel=base_travel,
                    distance_rows=distance_rows)

    def get_agent_obs(self,agent_id):
        i = int(agent_id)
        if i!=agent_id or not 0<=i<self.n_agents:
            raise IndexError("invalid agent")
        if self._graph_geometry is None:
            self._graph_geometry = self._epoch_geometry()
        g = self._graph_geometry
        ids, local = g["ids"], g["local"]
        n, m = self.n_agents, len(ids)
        true_pos, public_pos, visible = g["true_pos"], g["public_pos"], g["visible"]
        seen = visible[i]
        has_sight = self._seen_leg[i] == self.leg
        reply_leg, reply_eta, reply_z, reply_time = self._knowledge.rows[i].T
        queried = reply_leg == self.leg
        if self._withheld is not None and self._withheld[0] == i:
            queried[self._withheld[1]] = False
        use_reply = queried & (~has_sight | (reply_time >= self._seen_time[i]))
        pos = np.where(seen[:,None], true_pos, np.where(has_sight[:,None], self._seen_pos[i], public_pos))
        known_z = np.where(seen, self.regime, np.where(use_reply, reply_z, np.where(has_sight, self._seen_z[i], -2)))
        eta = np.where(seen, self._sensed_arrivals(), np.where(use_reply, reply_eta, self._seen_eta[i]))
        stamp = np.where(use_reply, reply_time, np.where(has_sight, self._seen_time[i], self._broadcast_time))
        age = np.where(seen, 0., self.t-stamp)
        active_leg, overdue = g["active_leg"], g["overdue"]
        p, mean, var, voi = (g[key].copy() for key in ("p","mean","var","voi"))
        known = known_z!=-2
        mean[known] = np.maximum(0.,eta[known]-self.t)*active_leg[known]
        p[known] = (known_z[known]==1)*active_leg[known]
        var[known] = 0.
        mean[self.arrival_ack] = var[self.arrival_ack] = 0.
        eligible = (overdue > 0) & ~seen & ~queried & ~has_sight
        if self.budget <= 0 or self.p_disrupt <= 0:
            eligible.fill(False)
        elif self._pending:
            # In-flight queries are sparse (bounded by the message budget).
            for owner, peer in self._pending:
                if owner == i:
                    eligible[peer] = False
            if self.share_query_replies and self.public_pending_queries:
                for peer, leg in self._pending_legs:
                    if self.leg[peer] == leg:
                        eligible[peer] = False
        voi[~eligible] = 0.
        agent = np.column_stack((pos,self.speeds,overdue,age,p,mean,var,voi,seen,queried,
                                 np.arange(n)==i,np.full(n,self.budget/max(1,self.query_budget)),self.skills))
        at = np.zeros((n,m+1,(len(AT_FEATURES)+int(self.reserve_graph or self.team_gate is not None)) if self.cosy else 6),dtype=np.float32)
        if m:
            travel = g["base_travel"][seen.astype(int), np.arange(n)]
            # An out-of-sight peer may have a private last sighting on this leg.
            stale = np.flatnonzero(~seen & has_sight)
            if len(stale):
                rows = g["distance_rows"]
                points = [tuple(pos[j]) for j in stale]
                missing = list(dict.fromkeys(point for point in points if point not in rows))
                if missing:
                    rows.update(zip(missing, self.world.distance_matrix(missing,self.tasks[ids])))
                travel[stale] = np.stack([rows[point] for point in points])/self.speeds[stale,None]
            travel = self._belief_travel(i, pos, ids, travel)
            committed, match = g["committed"], g["match"]
            # Each edge compares its ETA to the latest OTHER member's estimated
            # ETA. A lone agent has no synchronization gap.
            coalition_eta = np.where(committed,mean[:,None],-np.inf)
            latest = coalition_eta.max(axis=0)
            second = np.partition(coalition_eta,-2,axis=0)[-2] if n>1 else np.full(m,-np.inf)
            peers = np.where(coalition_eta==latest,second,latest)
            gap = np.where(np.isfinite(peers),peers-np.where(committed,mean[:,None],travel),0.)
            reliable = committed & ((overdue == 0) | (not self.gates.allow_substitution))[:,None]
            # Taking max with the candidate's own ETA already accounts for its
            # current reservation if present; including it twice cannot change max.
            latest_reliable = np.where(reliable,mean[:,None],0.).max(axis=0)
            completion = np.maximum(np.where(committed,mean[:,None],travel),latest_reliable) + self.durations[ids]
            at[:,1:,:6] = np.stack((travel,match,gap,committed,g["completes"],completion),axis=-1)
        aa = g["aa"].copy()
        aa[:,:,2] = p
        aa[:,:,3] = eligible
        np.fill_diagonal(aa[:,:,3],0.)
        mask = self.gates.task_mask(self.skills[i],g["req"],g["reserved"],
                                    g["count"],local.get(self.commitment[i],-1),self._can_leave(i),
                                    local.get(self.focus,-1))
        task = g["task"].copy()
        task[1:, 5] = self.weights[ids]  # mission weights can be edited between decisions
        if self.cosy:
            old = np.array([local.get(j,-1)+1 for j in self.commitment],dtype=np.int32)
            agent = add_cosy(agent,task,at,mask,i,self.mode=="horizon",max(0.,self.horizon-self.t),self.horizon,old,self.status=="idle",self.complete_feature)
            if self.team_gate is not None:
                if i in self._idle and self.focus < 0:
                    feasible = mask[1:]
                    complete = feasible & (at[i,1:,13] > 0)
                    available, has_feasible = bool(complete.any()), bool(feasible.any())
                    if self.team_gate != "baseline":
                        mask[0] = not available
                        if available and self.team_gate in ("strict","auto"):
                            feasible[:] = complete
                        elif not available and self.team_gate in ("auto","soft_auto"):
                            feasible[:] = False
                    if self._withheld is None:
                        self.gate_turn = (self.t, i, available, has_feasible, mask.copy())
                if not self.reserve_graph:
                    at = at[:,:,:13]
        elif self.deadline and self.mode=="horizon":
            mask[1:] &= at[i,1:,5] <= self.horizon-self.t
            if not mask.any(): mask[0]=True
        if (self.team_gate is None or not self.cosy) and i in self._idle and self.focus < 0 and self._withheld is None:
            feasible = mask[1:]
            cover = self.reliable_reserved[ids] + self.skills[list(self._idle)].sum(0)
            available = bool(np.any(feasible & np.all(cover >= self.requirements[ids], axis=1)))
            self.gate_turn = (self.t, i, available, bool(feasible.any()), mask.copy())
        return dict(task_ids=ids.copy(),task_feats=task,agent_feats=agent.astype(np.float32,copy=False),
                    agent_task_edge=at,agent_agent_edge=aa,task_mask=mask,query_mask=np.r_[True,eligible])

    def decision_agents(self):
        """Return indices of agents with >1 legal task or >1 legal query action."""
        ids = self.task_ids
        has_overdue_budget = (self.budget > 0 and self.p_disrupt > 0 and
                              bool(np.any((self.commitment >= 0) & (self.t > self.nominal))))
        active = []
        for i in range(self.n_agents):
            if self.status[i] == "idle":
                if len(ids):
                    active.append(i)
                continue
            if self._can_leave(i) and len(ids):
                active.append(i)
                continue
            if has_overdue_budget and any(self._query_ok(i, j) for j in range(self.n_agents)):
                active.append(i)
        return active

