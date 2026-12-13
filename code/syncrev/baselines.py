"""Matched SyncRev comparators. Each call returns the two frozen action vectors.

All non-oracle bids and decisions use the requesting robot's actor graph. No bid
packets or progress observations are exchanged behind the environment's back.
A zero token preserves the existing reservation. Forced HGCM recovery, arbitration,
query delivery and the common random numbers belong to the environment.
`last_timing` and `timings` give per-fleet-decision wall seconds, including graphs.
"""
import math
import time

import numpy as np

from .env import AGENT_FEATURES, AT_FEATURES, TASK_FEATURES

A = {k: j for j, k in enumerate(AGENT_FEATURES)}
T = {k: j for j, k in enumerate(TASK_FEATURES)}
E = {k: j for j, k in enumerate(AT_FEATURES)}


class _Timed:
    def reset(self):
        self.timings = []
        self.last_timing = {}
        self._env = None
        self._last_t = -math.inf

    def decide_agent(self, env, i):
        return self._turn(env, i, _View(env.get_agent_obs(i), i))

    def _decide(self,env):
        actions = np.zeros((2,env.n_agents),int)
        for i in env.decision_agents():
            actions[:,i] = self.decide_agent(env,i)
        return tuple(actions)

    def __call__(self, env):
        if self._env is not None and (self._env is not env or env.t < self._last_t):
            self.reset()
        self._env = env
        self._last_t = env.t
        tick = time.perf_counter()
        self.last_timing = {"time": float(env.t)}
        actions = self._decide(env)
        self.last_timing["decision_time"] = time.perf_counter() - tick
        self.timings.append(self.last_timing.copy())
        return actions


class _View:
    """One robot's graph. Times in seconds, IDs here are actor tokens."""
    def __init__(self, obs, i):
        self.obs, self.i = obs, i
        self.a, self.t = obs["agent_feats"], obs["task_feats"]
        edges = obs["agent_task_edge"]
        self.travel = edges[:, :, E["travel"]]
        self.match = edges[:, :, E["match"]]
        self.members = edges[:, :, E["committed"]].astype(bool)
        self.old = self.members.argmax(axis=1)
        self.skill = self.a[:, A["skill_0"]:A["skill_4"]+1]
        self.req = self.t[:, T["require_0"]:T["reserved_0"]]
        self.rem = self.a[:, A["remaining"]]
        self.overdue = self.a[:, A["overdue"]] > 0
        self._costs = {}
        self.options = [int(k) for k in np.flatnonzero(obs["task_mask"][1:]) + 1
                        if k != self.old[i]]

    def completion(self, k, with_self, remaining=None):
        """Predict first skill coverage by incumbents and earliest available substitutes.

        A substitute on another job is available after its reported remaining leg
        and service. Its onward travel is approximated from the actor's edge.
        Excluding the focal robot in both counterfactuals measures marginal gain.
        """
        if remaining is None and (k, with_self) in self._costs:
            return self._costs[k, with_self]
        cache = remaining is None
        remaining = self.rem if cache else remaining
        eta = self.travel[:, k].astype(float)
        other = (self.old != 0) & (self.old != k)
        eta[other] += remaining[other] + self.t[self.old[other], T["duration"]]
        eta[self.members[:, k]] = remaining[self.members[:, k]]
        if not with_self:
            eta[self.i] = np.inf
        elif self.old[self.i] != k:
            eta[self.i] = self.travel[self.i, k]
        committed = self.members[:, k].copy()
        committed[self.i] = with_self
        if np.all(self.skill[committed].sum(axis=0) >= self.req[k]):
            # A fully reserved coalition can finish with its actual incumbents.
            # Crediting every idle bystander with a rescue in the stay scenario
            # would erase the focal bidder's marginal gain before it ever acts.
            eta[~committed] = np.inf
        order = np.argsort(eta, kind="stable")
        enough = np.all(np.cumsum(self.skill[order], axis=0) >= self.req[k], axis=1)
        hit = np.flatnonzero(enough)
        # A unique missing skill needs a replacement beyond the local planning
        # window. Use an explicit finite opportunity cost in both counterfactuals.
        duration = float(self.t[k, T["duration"]])
        penalty = 2 * (float(np.max(self.travel[:, k])) + float(np.max(self.rem)) + duration + 1)
        start = eta[order[hit[0]]] if len(hit) else np.inf
        cost = (float(start) if np.isfinite(start) else penalty) + duration
        if cache:
            self._costs[k, with_self] = cost
        return cost

    def marginal(self, k, remaining=None):
        return self.t[k, T["weight"]] * (self.completion(k, False, remaining)
                                         - self.completion(k, True, remaining))

    def switch_gain(self, k, remaining=None):
        old = self.old[self.i]
        return self.marginal(k, remaining) - (self.marginal(old, remaining) if old else 0.)

    def value(self, k, remaining=None):
        return float(self.t[k, T["weight"]]) / self.completion(k, True, remaining)


class SyncGreedyBaseline(_Timed):
    """Dai-style commit-once nearest skill contribution with a synchronization tie cost.

    This actor never requests a revision. Any forced release by the shared HGCM
    recovery mechanism remains visible in the environment's event log.
    """
    def __init__(self):
        self.reset()

    def _turn(self, env, i, v):
        if v.old[i] or not v.options:
            return 0,0
        gap = v.obs["agent_task_edge"][i, :, E["sync_gap"]]
        def score(k):
            cost = 1 + v.travel[i,k] + max(0.,gap[k]) + v.t[k,T["duration"]]
            return v.match[i,k] * v.t[k,T["weight"]] / cost
        return max(v.options,key=score),0


class PCFAScreenBaseline(_Timed):
    """PCFA local bidding/coalition formation with path-arrival screening.

    Each actor reconstructs the geometric bids of idle peers from its own graph.
    It greedily assembles skill-complete teams, awards the most valuable feasible
    team, removes its winners, and repeats. No additional auction telemetry enters
    an actor graph. Existing commitments can rebid on polling/overdue events.
    """
    def __init__(self, alpha=.055, revision_interval=5., revision_margin=.08):
        if alpha < 0 or revision_interval <= 0 or revision_margin < 0:
            raise ValueError("invalid auction parameters")
        self.alpha, self.interval, self.margin = alpha, revision_interval, revision_margin
        self.reset()

    def _award(self, env, v):
        i, old = v.i, v.old[v.i]
        periodic = math.floor(env.t / self.interval) != math.floor((env.t-env.dt) / self.interval)
        late = old and np.any(v.members[:, old] & (v.a[:, A["overdue"]] > 0))
        if not v.options or (old and not (periodic or late)):
            return 0
        # The hypothetical withdrawal by the focal bidder is private to its auction.
        members = v.members.copy()
        members[i] = False
        pool = set(map(int, np.flatnonzero(v.old == 0))) | {i}
        jobs = set(range(1, len(v.t)))
        if old:
            jobs.discard(old)
        while pool and jobs:
            winner = None
            for k in sorted(jobs):
                incumbents = members[:, k]
                reliable = incumbents & ~v.overdue if env.gates.allow_substitution else incumbents
                deficit = np.maximum(0, v.req[k] - v.skill[reliable].sum(axis=0))
                if not deficit.any():
                    continue
                team = []
                latest = float(np.max(v.rem[reliable], initial=0.))
                base = float(v.t[k, T["weight"]] * v.req[k].sum())
                remaining = sorted(pool)
                while deficit.any() and remaining:
                    bids = []
                    for j in remaining:
                        if j == i and k not in v.options:
                            continue
                        eta = float(v.travel[j, k])
                        if np.any(incumbents & ~reliable):
                            # Skip a redundant bid when the believed incumbents
                            # already cover its skills by the bidder's ETA.
                            arriving = reliable | (incumbents & (v.rem <= eta))
                            rescue = np.maximum(0, v.req[k]-v.skill[arriving].sum(axis=0))
                            if not np.any(np.minimum(v.skill[j], np.minimum(deficit, rescue))):
                                continue
                        start = max(latest, eta)
                        if env.t + start + v.t[k, T["duration"]] > env.limit:
                            continue
                        contribution = float(np.minimum(v.skill[j], deficit).sum())
                        if contribution:
                            utility = base * math.exp(-self.alpha * (eta + max(0., latest-eta)))
                            bids.append((utility * contribution, -eta, -j))
                    if not bids:
                        break
                    _, _, neg_id = max(bids)
                    j = -neg_id
                    team.append(j)
                    remaining.remove(j)
                    latest = max(latest, float(v.travel[j, k]))
                    deficit = np.maximum(0, deficit - v.skill[j])
                if deficit.any() or not team:
                    continue
                utility = base * math.exp(-self.alpha * latest)
                offer = (utility / len(team), -latest, -k, team, utility)
                if winner is None or offer[:3] > winner[:3]:
                    winner = offer
            if winner is None:
                break
            _, _, nk, team, utility = winner
            if i in team:
                return -nk if not old or v.switch_gain(-nk) > self.margin else 0
            jobs.remove(-nk)
            pool.difference_update(team)
        return 0

    def _turn(self,env,i,v):
        return self._award(env,v),0


def _allocate(candidates, allowance, n):
    """Use the frozen public ID arbitration order without transmitting private scores."""
    q = np.zeros(n, int)
    for _, i, j in sorted(candidates, key=lambda x: x[1])[:allowance]:
        q[i] = j+1
    return q


class VoIGreedyBaseline(_Timed):
    """Bilateral coalition-completion revision and frozen Proposition 1a/1b VoI."""
    def __init__(self, tau_voi=0., revision_margin=.5, pace_budget=True):
        if min(tau_voi, revision_margin) < 0:
            raise ValueError("negative threshold")
        self.tau_voi, self.margin, self.pace_budget = tau_voi, revision_margin, pace_budget
        self.reset()

    def _turn(self,env,i,v):
        task = 0
        if v.options:
            gain,_,nk = max((v.switch_gain(k),v.value(k),-k) for k in v.options)
            if not v.old[i] or gain > self.margin:
                task = -nk
        peers = np.flatnonzero(v.obs["query_mask"][1:])
        if len(peers) and self.allowance(env):
            j = int(peers[np.argmax(v.a[peers,A["voi"]])])
            if v.a[j,A["voi"]] > self.tau_voi:
                return task,j+1
        return task,0

    def allowance(self,env):
        if self.pace_budget and env.mode == "horizon":
            quota = math.ceil(env.query_budget * min(1., (env.t+env.dt)/env.horizon))
            return max(0,quota-(env.query_budget-env.budget))
        return env.budget

    def _decide(self,env):
        t,q = super()._decide(env)
        q[np.flatnonzero(q)[self.allowance(env):]] = 0
        return t,q


class QueryRuleWrapper(_Timed):
    """Replace only the query actions of a callable, retaining its task actions.

    best_voi faithfully adapts Best et al. (ICRA 2018) to delayed progress queries:
    information value is the expected change in predicted coalition start time.
    acdmta_cert faithfully adapts Zhao et al. (Drones 2026) to heterogeneous
    rendezvous: request a relevant stale ETA only when the top two local assignment
    utility intervals overlap. R0/R1 bounds use conditional mean residuals under
    each regime (a scenario certificate, not a bound on exponential sample paths).
    tau_th is a validation parameter (seeds 100001..100020).
    """
    MODES = ("never", "periodic", "threshold", "best_voi", "acdmta_cert")

    ALL_MODES = (*MODES,"native","oracle")

    def __init__(self, policy, mode, interval=5., tau_th=3.):
        if mode not in self.ALL_MODES or interval <= 0 or tau_th < 0:
            raise ValueError("invalid query rule or threshold")
        self.policy, self.mode, self.interval, self.tau_th = policy, mode, interval, tau_th
        # Wrapping a task actor halfway through a mission must retain its state.
        super().reset()

    def reset(self):
        super().reset()
        if hasattr(self, "policy") and hasattr(self.policy, "reset"):
            self.policy.reset()

    def _request(self, env, v, peers):
        if self.mode == "oracle":
            # Privileged comparator only: spend on an eligible outstanding severe leg.
            candidates = [int(j) for j in peers if env.regime[j] == 1 and env.arrival[j] > env.t+env.comm_latency]
            if not candidates:
                return None
            j = max(candidates,key=lambda j:env.arrival[j])
            return env.arrival[j]-env.t,j
        age = v.a[:, A["overdue"]]
        if self.mode in ("periodic", "threshold"):
            j = int(peers[np.argmax(age[peers])])
            if self.mode == "threshold" and age[j] <= self.tau_th:
                return None
            return float(age[j]), j
        options = v.options + ([int(v.old[v.i])] if v.old[v.i] else [])
        if not options:
            return None
        short = 1/env.mu_s
        delta = env.comm_latency
        floor = np.maximum(0.,env.delta_min-age)
        # Eligible legs are confirmed absent. Their graph posterior is already
        # conditional on survival at request time. Account for arrivals in transit.
        p = v.a[peers,A["severe"]].astype(float)
        ps = (1-p)*np.exp(-env.mu_s*delta)
        pl = p*np.exp(-env.mu_l*np.maximum(0.,delta-floor[peers]))
        long = np.maximum(0.,floor-delta) + 1/env.mu_l
        base = np.maximum(v.rem - delta, 0.)
        if self.mode == "acdmta_cert":
            if len(options) < 2:
                return None
            old = int(v.old[v.i])
            # Comparing two switches cancels the shared donor loss. Staying
            # retains the donor's marginal contribution as its opportunity value.
            score = v.marginal if old else v.value
            top = sorted(options, key=lambda k: -score(k, base))[:2]
            low, high = base.copy(), base.copy()
            low[peers], high[peers] = short, long[peers]
            if old:
                bounds = [(v.t[k,T["weight"]] * (v.completion(k,False,low)-v.completion(k,True,high)),
                           v.t[k,T["weight"]] * (v.completion(k,False,high)-v.completion(k,True,low)))
                          for k in top]
            else:
                bounds = [(v.value(k, high), v.value(k, low)) for k in top]
            if max(x[0] for x in bounds) > min(x[1] for x in bounds):
                return None
            # How strongly this individual record can change the top-two margin.
            # Vary it at both collective interval endpoints to catch shared bottlenecks.
            def impact(j):
                effects = []
                for endpoint in (low, high):
                    lo, hi = endpoint.copy(), endpoint.copy()
                    lo[j], hi[j] = short, long[j]
                    effects.append(abs((score(top[0], lo)-score(top[1], lo)) -
                                       (score(top[0], hi)-score(top[1], hi))))
                return max(effects)
            scores = [(impact(int(j))*float(ps[h]+pl[h]), int(j)) for h, j in enumerate(peers)]
        else:
            scores = []
            for h, j in enumerate(peers):
                k = int(v.old[j])
                if not k or k not in options:
                    continue
                starts = []
                for residual in (0., short, long[j]):
                    scenario = base.copy()
                    scenario[j] = residual
                    # A substitute can remove ETA uncertainty from the rescued
                    # task. Price the uncertain incumbent in the stay branch too.
                    starts.append([v.completion(k, include, scenario) for include in (False, True)])
                probs = np.array([1-ps[h]-pl[h], ps[h], pl[h]])
                starts = np.array(starts)
                value = float(np.max(probs @ np.abs(starts - probs @ starts)))
                scores.append((value, int(j)))
        if not scores:
            return None
        value, peer = max(scores, key=lambda x: (x[0], -x[1]))
        return (value, peer) if value > 1e-8 else None

    def query_for(self,env,i,obs):
        if self.mode == "never" or not env.budget:
            return 0
        if self.mode == "periodic" and math.floor(env.t/self.interval) == math.floor((env.t-env.dt)/self.interval):
            return 0
        peers = np.flatnonzero(obs["query_mask"][1:])
        choice = self._request(env,_View(obs,i),peers) if len(peers) else None
        return choice[1]+1 if choice else 0

    def decide_agent(self,env,i):
        decide = getattr(self.policy,"decide_agent",None) or getattr(self.policy,"act_agent",None)
        if decide is None:
            # Legacy fleet callables are recomputed on the current turn's ledger.
            tasks,queries = getattr(self.policy,"act_env",self.policy)(env)
            task,q = tasks[i],queries[i]
        else:
            task,q = decide(env,i)
        return task,q if self.mode == "native" else self.query_for(env,i,env.get_agent_obs(i))

    def _decide(self, env):
        task, native = getattr(self.policy, "act_env", self.policy)(env)
        if self.mode == "native":
            return task,native
        q = np.zeros(env.n_agents, int)
        if self.mode == "never" or not env.budget:
            return task, q
        if self.mode == "periodic" and math.floor(env.t/self.interval) == math.floor((env.t-env.dt)/self.interval):
            return task, q
        requests = []
        for i in env.decision_agents():
            obs = env.get_agent_obs(i)
            peers = np.flatnonzero(obs["query_mask"][1:])
            if len(peers):
                result = self._request(env, _View(obs, i), peers)
                if result:
                    requests.append((result[0], i, result[1]))
        return task, _allocate(requests, env.budget, env.n_agents)


class OracleMILPBaseline(_Timed):
    """Privileged deterministic CTAS-D / D-ITAGS-style rolling MILP comparator.

    Binary robot paths couple skill coverage with synchronized starts, service,
    inter-task travel, and (static missions) depot return. A complete static
    window schedules every job. A larger instance solves overlapping windows;
    a horizon window maximizes delivered weight before minimizing makespan.
    True current leg state is known, future random disruptions are not.
    CBC's validated integer incumbent is usable after timeout. Without an
    incumbent or an available backend, keep commitments and auction idle robots
    into horizon-feasible teams. The solver status and fallback flag accompany
    every decision.
    """
    def __init__(self, time_limit_s=10., rolling_time_limit_s=2., replan_interval=12.,
                 max_plan_tasks=10):
        if min(time_limit_s, rolling_time_limit_s, replan_interval) <= 0 or max_plan_tasks < 1:
            raise ValueError("positive MILP limits required")
        self.time_limit_s, self.rolling_time_limit_s = time_limit_s, rolling_time_limit_s
        self.replan_interval, self.max_plan_tasks = replan_interval, max_plan_tasks
        self.reset()

    def reset(self):
        super().reset()
        self.signature = None
        self.next_replan = 0.
        self.plan = {}
        self.last_solver = dict(solver_status="Idle", timed_out=False, solver_fallback=False)
        self.fallback = PCFAScreenBaseline()

    def decide_agent(self,env,i):
        # Replan on common epoch boundaries; revalidate each planned award on the live ledger.
        if self._env is not env or self._last_t != env.t:
            self(env)
        if self.last_solver.get("solver_fallback"):
            return self.fallback.decide_agent(env,i) if env.commitment[i] < 0 else (0,0)
        obs = env.get_agent_obs(i)
        hits = np.flatnonzero(obs["task_ids"] == self.plan.get(i,-1))
        token = int(hits[0]+1) if len(hits) else 0
        return (token if token and obs["task_mask"][token] else 0),0

    def _solve(self, env, state, ids, masks, limit):
        import pulp as lp

        n = env.n_agents
        old = state["commitment"]
        positions = state["positions"].copy()
        ready = state["remaining_execution"].copy()
        executing = state["status"] == "executing"
        positions[executing] = env.tasks[old[executing]]
        travel = env.world.distance_matrix(positions, env.tasks[ids]) / env.speeds[:, None]
        travel += ready[:, None]
        for j, k in enumerate(ids):
            keep = old == k
            travel[keep, j] = state["remaining_travel"][keep]
        protected = set(old[old >= 0].tolist())
        window = sorted(range(len(ids)), key=lambda j: (ids[j] not in protected,
                        float(travel[:, j].min())+env.durations[ids[j]], int(ids[j])))
        window = window[:max(self.max_plan_tasks, sum(int(k in protected) for k in ids))]
        ids, travel = ids[window], travel[:, window]
        jobs = range(len(ids))
        task_xy = env.tasks[ids]
        distances = env.world.distance_matrix(task_xy)
        home = env.world.distance_matrix(task_xy, env.depots) / env.speeds
        idle_home = env.world.distance_matrix(positions, env.depots).diagonal() / env.speeds
        dur = env.durations[ids]
        horizon = float(env.limit - env.t)
        # Valid schedule/relaxation bound even for long current severe legs.
        longest = max(float(distances.max()/env.speeds.min()), float(home.max()),
                      float(idle_home.max()), float(travel.max()))
        upper = min(horizon, float(travel.max()) + (len(ids)+1)*(longest+float(dur.max())+1))
        big = upper + longest + float(dur.max()) + 1
        model = lp.LpProblem("sync_rendezvous", lp.LpMinimize)
        def binary(name):
            return lp.LpVariable(name, cat="Binary")
        picked = [binary(f"do_{j}") for j in jobs]
        start = [lp.LpVariable(f"start_{j}", 0, upper) for j in jobs]
        end = lp.LpVariable("makespan", 0, upper)
        service_end = lp.LpVariable("last_service", 0, upper) if env.mode == "makespan" else end
        if env.mode == "makespan":
            model += service_end >= float(ready.max())
        recruit = {}
        first = {}
        opening = [binary(f"open_{j}") for j in jobs]
        all_static = env.mode == "makespan" and len(ids) == sum(
            not np.isfinite(env.started[k]) for k in env.task_ids)
        task_slots = {k: t for t, k in enumerate(env.task_ids, 1)}
        for j in jobs:
            model += start[j] + dur[j]*picked[j] <= service_end
            if all_static:
                model += picked[j] == 1
        for i in range(n):
            usable = [j for j in jobs if (env.skills[i]*env.requirements[ids[j]]).any()]
            source, sink, arcs = {}, {}, {}
            for j in usable:
                k = ids[j]
                recruit[i,j] = binary(f"x_{i}_{j}")
                model += recruit[i,j] <= picked[j]
                # A busy executing robot may be recruited after release, but
                # has no immediate dispatch token until it finishes service.
                if executing[i] or masks[i][task_slots[k]]:
                    source[j] = first[i,j] = binary(f"first_{i}_{j}")
                    model += start[j] >= travel[i,j] - big*(1-source[j])
                    if not executing[i]:
                        model += opening[j] >= source[j]
                sink[j] = binary(f"last_{i}_{j}")
                if env.mode == "makespan":
                    # The frozen executor dispatches every robot home together
                    # at the last service completion.
                    model += end >= service_end+home[j,i] - big*(1-sink[j])
            for j in usable:
                for k in usable:
                    if j == k:
                        continue
                    arcs[j,k] = binary(f"arc_{i}_{j}_{k}")
                    model += start[k] >= start[j]+dur[j]+distances[j,k]/env.speeds[i] - big*(1-arcs[j,k])
            model += lp.lpSum(source.values()) <= 1
            if env.mode == "makespan":
                model += end >= service_end + idle_home[i] - big*lp.lpSum(source.values())
            for j in usable:
                model += source.get(j, 0)+lp.lpSum(arcs[k,j] for k in usable if k!=j) == recruit[i,j]
                model += sink[j]+lp.lpSum(arcs[j,k] for k in usable if k!=j) == recruit[i,j]
            if old[i] >= 0 and not executing[i]:
                same = np.flatnonzero(ids == old[i])
                if len(same):
                    j = int(same[0])
                    # No detach-to-idle action. A finite shift may end while a
                    # late robot is still committed to an unfinished job. Keep
                    # its reservation without forcing the MILP to finish it.
                    retain = 0 if all_static else binary(f"retain_{i}")
                    model += lp.lpSum(source.values()) + retain == 1
                    model += opening[j] >= retain
                    if not env._can_leave(i):
                        model += source[j] + retain == 1
        if env.gates.use_open_cap:
            fixed_open = np.count_nonzero(np.isfinite(env.started) & ~env.finished)
            model += lp.lpSum(opening) <= max(0, env.gates.k_open-fixed_open)
        for j in jobs:
            for b in np.flatnonzero(env.requirements[ids[j]]):
                model += lp.lpSum(env.skills[i,b]*recruit[i,j] for i in range(n) if (i,j) in recruit
                                  ) >= env.requirements[ids[j],b]*picked[j]
        # For arbitrary (including fractional) task weights use sequential solves
        # rather than a guessed big-M weight that may swap the objective order.
        # With all-zero rewards every schedule ties in weighted throughput.
        # Use completed count as the observationally meaningful tie breaker.
        priority = env.weights[ids] if np.any(env.weights[ids]) else np.ones(len(ids))
        value = lp.lpSum(float(priority[j]) * picked[j] for j in jobs)
        schedule_cost = end
        model += schedule_cost if all_static else -value
        solver = lp.PULP_CBC_CMD(msg=False, threads=1, timeLimit=limit, options=["randomSeed 1"])
        if not solver.available():
            raise RuntimeError("CBC unavailable")
        solver_seconds = 0.
        def run(solver):
            nonlocal solver_seconds
            tick = time.perf_counter()
            try:
                model.solve(solver)
            except lp.PulpSolverError as exc:
                raise RuntimeError(f"CBC failed: {exc}") from exc
            finally:
                solver_seconds += time.perf_counter()-tick
            status = lp.LpStatus[model.status]
            valid = model.sol_status in (lp.LpSolutionOptimal, lp.LpSolutionIntegerFeasible)
            valid = valid and model.valid(eps=2e-4)
            stopped = (model.sol_status == lp.LpSolutionIntegerFeasible or status == "Not Solved")
            if model.sol_status == lp.LpSolutionIntegerFeasible:
                status = "Integer feasible"
            plan = {i: int(ids[j]) for (i,j), var in first.items()
                    if valid and var.varValue is not None and var.varValue > .5}
            return dict(solver_status=status, timed_out=stopped, solver_fallback=not valid,
                        objective_stage="schedule" if all_static else "throughput",
                        window_tasks=len(ids), makespan_plan=float(end.value()) if valid else None), plan
        clock = time.perf_counter()
        stats, plan = run(solver)
        if not all_static and not stats["solver_fallback"] and not stats["timed_out"]:
            incumbent = sum(float(priority[j]) for j in jobs if picked[j].value() > .5)
            model += value >= incumbent
            model.setObjective(schedule_cost)
            left = limit - (time.perf_counter()-clock)
            if left > 0.:
                solver.timeLimit = left
                stats2, plan2 = run(solver)
                if not stats2["solver_fallback"]:
                    stats, plan = stats2, plan2
                    stats["objective_stage"] = "schedule"
                else:
                    stats["timed_out"] = stats2["timed_out"]
                    stats["solver_status"] = "Throughput optimal, schedule " + stats2["solver_status"].lower()
            else:
                stats["timed_out"] = True
                stats["solver_status"] = "Throughput optimal, schedule budget exhausted"
        stats["solver_time"] = solver_seconds
        return stats, plan

    def _decide(self, env):
        state = env.get_privileged_state()
        ids = env.task_ids[np.isinf(env.started[env.task_ids])]
        severe = tuple((int(i),int(env.leg[i])) for i in
                       np.flatnonzero((state["regimes"] == 1) & (state["status"] == "travel")))
        signature = (tuple(ids), int(env.finished.sum()), severe, env.focus)
        masks = [env.get_agent_obs(i)["task_mask"] for i in range(env.n_agents)]
        if len(ids) and (signature != self.signature or env.t >= self.next_replan):
            limit = self.time_limit_s if self.signature is None else min(self.time_limit_s, self.rolling_time_limit_s)
            clock = time.perf_counter()
            try:
                stats, self.plan = self._solve(env, state, ids, masks, limit)
            except (ImportError, OSError, RuntimeError) as exc:
                stats = dict(solver_status=f"{type(exc).__name__}: {exc}", timed_out=False, solver_fallback=True)
                self.plan = {}
            stats["planning_time"] = time.perf_counter()-clock
            stats.setdefault("solver_time", 0.)
            self.last_solver = stats
            self.last_timing.update(stats, replanned=True)
            self.signature, self.next_replan = signature, env.t+self.replan_interval
        else:
            self.last_timing.update(self.last_solver, replanned=False, solver_time=0., planning_time=0.)
        if self.last_solver.get("solver_fallback"):
            task, queries = self.fallback(env)
            task[state["commitment"]>=0] = 0
            return task, queries
        task = np.zeros(env.n_agents, int)
        slots = {k: s for s, k in enumerate(env.task_ids, 1)}
        for i,k in self.plan.items():
            slot = slots.get(k, 0)
            if slot and k != env.commitment[i] and masks[i][slot]:
                task[i] = slot
        return task, np.zeros_like(task)


