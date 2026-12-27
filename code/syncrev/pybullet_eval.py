"""Closed-loop 3D rigid-body rendezvous missions in 16 m Rooms/Aisles worlds.

From code/: python -m syncrev.pybullet_eval --seeds 301..320 --layouts rooms,aisles
    --policy voi --out results/e5
The layouts alternate over the seed list (20 paired missions, 10 per layout).
Each output JSON contains the seeded instance, physical hazard schedule, 1 Hz
3-D trajectories, raw event times and mission metrics. A reply reports onboard
route/controller ETA at delivery: future interactions with moving robots cannot
be measured in advance. No sampled leg delay or robot pose reset drives motion.
"""
import argparse
import hashlib
import heapq
import json
import math
import time
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import numpy as np

from .env import SyncRevEnv
from .maps import GridMap, get_map
from .baselines import PCFAScreenBaseline, QueryRuleWrapper, SyncGreedyBaseline, VoIGreedyBaseline

RADIUS = .18
ASSEMBLY = .75
COLORS = ((.12, .46, .81, 1), (.90, .41, .13, 1), (.25, .67, .38, 1),
          (.66, .32, .71, 1), (.90, .70, .15, 1))
BOUNDARY = ((-.25,8,.25,8.5), (16.25,8,.25,8.5), (8,-.25,8.5,.25), (8,16.25,8.5,.25))
# Blocks span a real passage from one static wall tip to the next wall/boundary.
GATES = {"rooms": ((5.6,10.2,.25,2.2), (10.4,5.4,.25,1.8)),
         "aisles": ((4.8,1.,.25,1.), (8.,15.,.25,1.))}
DRAG = {"rooms": ((5.6,10.2,2.2,2.3), (10.4,5.4,2.2,2.1)),
        "aisles": ((4.8,1.6,2.,1.6), (8.,14.4,2.,1.6))}


def _inside(xy, rect, extra=0.):
    x, y, hx, hy = rect
    return (np.abs(xy[..., 0]-x) <= hx+extra) & (np.abs(xy[..., 1]-y) <= hy+extra)


class _Navigation(GridMap):
    """Static grid metric with exact cached goal distance fields.

    A colliding cylinder can physically enter the planner's inflation margin.
    Connect such a pose to the closest node on its side of the obstacle for
    planning. Actor position features and all assembly checks retain the measured
    physical pose. Regular endpoints use the frozen GridMap connector.
    """
    def __init__(self, layout, block=None):
        super().__init__(layout)
        if block is not None:
            self.obstacles = (*self.obstacles, block)
            keep = ~_inside(self.points, block, self.inflation)
            self.ij, self.points = self.ij[keep], self.points[keep]
            self.index.fill(-1)
            self.index[tuple(self.ij.T)] = np.arange(len(self.points))
            self.weights = np.where(self.index >= 0, 1., np.inf).astype("float32")
        self.field = lru_cache(maxsize=128)(self._field)

    def nodes(self, points):
        xy = np.asarray(points, float).reshape(-1, 2)
        try:
            return super().nodes(xy)
        except ValueError:
            result = []
            for p in xy:
                if self.clear(p):
                    result.append(super().nodes([p])[0])
                    continue
                distance = ((self.points - p)**2).sum(axis=1)
                # A collision shell is thinner than the static wall. Select a
                # connector that never crosses the solid interior.
                for idx in np.argsort(distance, kind="stable"):
                    if self._solid_clear(p, self.points[idx]):
                        result.append(int(idx))
                        break
                else:
                    raise ValueError(f"no physical navigation connector at {p}")
            return np.array(result, int)

    def _solid_clear(self, a, b):
        for x,y,w,h in self.obstacles:
            enter, leave = 0., 1.
            for lo, hi, u, v in ((x-w,x+w,a[0],b[0]), (y-h,y+h,a[1],b[1])):
                if abs(v-u) < 1e-12:
                    if u < lo or u > hi:
                        enter, leave = 1., 0.
                        break
                else:
                    t, s = (lo-u)/(v-u), (hi-u)/(v-u)
                    enter, leave = max(enter,min(t,s)), min(leave,max(t,s))
            if enter <= leave:
                return False
        return True

    def _field(self, goal):
        graph = self._graph()
        distances = np.full(len(graph), np.inf)
        distances[goal] = 0.
        queue = [(0., goal)]
        while queue:
            cost, u = heapq.heappop(queue)
            if cost > distances[u]:
                continue
            for v, w in graph[u]:
                new = cost + w*self.grid
                if new < distances[v] - 1e-12:
                    distances[v] = new
                    heapq.heappush(queue, (new,v))
        return distances

    def distance_matrix(self, starts, goals=None):
        xy = np.asarray(starts, float).reshape(-1,2)
        dest = xy if goals is None else np.asarray(goals, float).reshape(-1,2)
        a, b = self.nodes(xy), self.nodes(dest)
        dist = np.column_stack([self.field(int(goal))[a] for goal in b])
        dist += np.linalg.norm(xy-self.points[a],axis=1)[:,None]
        dist += np.linalg.norm(dest-self.points[b],axis=1)
        dist[(xy[:,None,:] == dest).all(axis=2)] = 0.
        return dist


def mission_instance(seed, layout, n, m, horizon):
    if layout not in GATES or n < 5 or m < 1 or horizon <= 0:
        raise ValueError("Rooms/Aisles, at least five robots, and a positive mission size/time required")
    rng = np.random.default_rng(seed)
    world = get_map(layout)
    # Leave space for multiple distinct robot bodies at each assembly location.
    pool = [p for p in rng.permutation(world.points)
            if all(world.clear(p + np.array([dx,dy])) for dx in (-.52,.52) for dy in (-.52,.52))
            and not any(_inside(p, gate, .85) for gate in GATES[layout])]
    points = []
    for point in pool:
        if all(math.dist(point,p) >= 1.02 for p in points):
            points.append(point)
            if len(points) == n+m:
                break
    if len(points) != n+m:
        raise ValueError("fleet/task count exceeds available separated sites")
    species = np.arange(n)%5
    traits = np.eye(5, dtype=int)
    traits[0,1] = traits[3,4] = 1
    skills = traits[species]
    req = np.zeros((m,5), int)
    for r in req:
        sources = rng.choice(5, size=int(rng.integers(2,4)), replace=False)
        r[:] = traits[sources].sum(axis=0)
    releases = np.zeros(m)
    first = max(1, m//3)
    releases[first:] = np.sort(rng.uniform(.05*horizon,.83*horizon,m-first))
    instance = dict(skills=skills, requirements=req, tasks=np.array(points[n:]),
                    depots=np.array(points[:n]), releases=releases, speeds=np.array([1.1,1.25,.95,1.15,1.05])[species],
                    durations=rng.uniform(2.5,5.,m), weights=rng.integers(1,4,m))
    hazards = []
    first_gate = int(rng.integers(2))
    for order, frac in enumerate((.12,.53)):
        index = (first_gate+order)%2
        begin = int(horizon*(frac+rng.uniform(0,.035)))
        end = min(horizon, begin+max(1,int(.28*horizon)))
        hazards.append(dict(kind="block", index=index, rect=GATES[layout][index], begin=begin, end=end))
        # Independent low-speed patches at the OTHER passage, never an
        # artificial additive delay. The commanded maximum wheel speed is 35%.
        hazards.append(dict(kind="drag", index=1-index, rect=DRAG[layout][1-index],
                            begin=max(0,begin-int(.1*horizon)), end=min(horizon,end+int(.11*horizon))))
    return instance, hazards


class PhysicsEnv(SyncRevEnv):
    """Frozen ledger, sensing, actor graphs and delayed channel, with physical mobility."""
    def __init__(self, seed=301, layout="rooms", n_agents=10, n_tasks=16,
                 horizon=120., hz=60, query_budget=8, comm_latency=1., view_radius=2., mode="horizon", t_cap=360., **env_flags):
        if hz not in (60,120) or horizon != int(horizon):
            raise ValueError("use a whole-second horizon and 60/120 Hz physics")
        import pybullet as p
        instance, self.hazards = mission_instance(seed,layout,n_agents,n_tasks,horizon)
        super().__init__(n_agents,n_tasks,mode="horizon",family="MA-AT",layout=layout,
                         seed=seed,instance=instance,horizon=horizon,trace=True,
                         query_budget=query_budget,comm_latency=comm_latency,view_radius=view_radius,**env_flags)
        if mode not in ("horizon","makespan"):
            raise ValueError(mode)
        # Preserve releases and the physical disturbance schedule from the same 120 s mission.
        self.mode,self.t_cap=mode,t_cap
        self.limit=t_cap if mode=="makespan" else horizon
        self.depot_radius=RADIUS
        self.world = _Navigation(layout)
        self.alternates = [_Navigation(layout, rect) for rect in GATES[layout]]
        self.p, self.hz, self.tick = p, hz, 0
        self.client = p.connect(p.DIRECT)
        try:
            self._build()
        except BaseException:
            self.close()
            raise
        self.xyz = np.array([[*p[:2],.125] for p in self.depots])
        self.distance = np.zeros(n_agents)
        self.goal = self.depots.copy()
        self.routes = [None]*n_agents
        self.cursors = np.zeros(n_agents,int)
        self.route_map = np.full(n_agents,-1,int)
        self.block, self.block_body = -1, None
        self.drag = []
        self.effective_speed = self.speeds.copy()
        self.congested = np.zeros(n_agents,bool)
        self.dragged = np.zeros(n_agents,bool)
        self.severe = np.zeros(n_agents,bool)
        self.crew = {}
        self.contact_steps = self.ground_contact_steps = 0
        self.history = []
        self._refresh_hazards()
        self._sample()

    def reset(self, seed=None, instance=None):
        if getattr(self, "client", -1) < 0:
            return super().reset(seed, instance)
        if instance is not None:
            raise ValueError("physical mission instances are defined by layout, size and seed")
        config = dict(seed=self._seed_base if seed is None else seed, layout=self.world.layout,
                      n_agents=self.n_agents,n_tasks=self.n_tasks,horizon=self.horizon,hz=self.hz,
                      query_budget=self.query_budget,comm_latency=self.comm_latency,view_radius=self.view_radius,mode=self.mode,t_cap=self.t_cap)
        self.close()
        self.__init__(**config)
        return self

    def _build(self):
        p, cid = self.p, self.client
        p.setGravity(0,0,-9.81,physicsClientId=cid)
        p.setTimeStep(1/self.hz,physicsClientId=cid)
        p.setPhysicsEngineParameter(numSolverIterations=50, deterministicOverlappingPairs=1, physicsClientId=cid)
        floor = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=cid)
        self.floor = p.createMultiBody(0, floor, physicsClientId=cid)
        for wall in (*self.world.obstacles, *BOUNDARY):
            self._box(wall, (.42,.46,.50,1))
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=RADIUS, height=.25, physicsClientId=cid)
        self.bodies = []
        for i,xy in enumerate(self.depots):
            vis = p.createVisualShape(p.GEOM_CYLINDER,radius=RADIUS,length=.25,
                                      rgbaColor=COLORS[i%5],physicsClientId=cid)
            body = p.createMultiBody(1.,col,vis,[*xy,.125],physicsClientId=cid)
            p.changeDynamics(body,-1,lateralFriction=.12,restitution=0.,linearDamping=0.,
                             angularDamping=1.,localInertiaDiagonal=[0,0,0],physicsClientId=cid)
            self.bodies.append(body)

    def _box(self, rect, color):
        x,y,w,h = rect
        p, cid = self.p, self.client
        shape = p.createCollisionShape(p.GEOM_BOX,halfExtents=[w,h,.50],physicsClientId=cid)
        vis = p.createVisualShape(p.GEOM_BOX,halfExtents=[w,h,.50],rgbaColor=color,physicsClientId=cid)
        return p.createMultiBody(0,shape,vis,[x,y,.25],physicsClientId=cid)

    def close(self):
        if self.client >= 0:
            self.p.disconnect(self.client)
            self.client = -1

    def _refresh_hazards(self):
        current = [h for h in self.hazards if h["begin"] <= self.t < h["end"]]
        self.drag = [h for h in current if h["kind"] == "drag"]
        block = next((h for h in current if h["kind"] == "block"), None)
        target = -1 if block is None else block["index"]
        if target == self.block:
            return
        if self.block_body is not None:
            self.p.removeBody(self.block_body,physicsClientId=self.client)
            self._log("block_removed",index=self.block)
            self.block_body = None
            self.block = -1
        # Never insert a rigid body through an existing robot. Log the actual
        # closure time in addition to the common exogenous closure request.
        if block and not np.any(_inside(self.position, block["rect"], RADIUS+.02)):
            self.block_body = self._box(block["rect"], (.72,.23,.12,1))
            self.block = target
            self._log("block_installed",index=target,scheduled=block["begin"],rect=block["rect"])

    def _position(self,i):
        return self.position[i]

    def _schedule(self,t,kind,*args):
        if kind not in ("arrive","start","finish"):
            super()._schedule(t,kind,*args)

    def _handle(self,kind,args):
        if kind == "reply":
            i,j,leg,_,_ = args
            if leg != self.leg[j] or self.commitment[j] < 0:
                self._log("reply_stale",agent=int(i),peer=int(j),requested_leg=int(leg),
                          current_leg=int(self.leg[j]))
        super()._handle(kind,args)

    def _travel(self, i, j):
        # Shared reservations, revision costs, nominal intent and cascade accounting.
        # Disable the fast simulator's sampled leg delay and scheduled arrival.
        probability = self.p_disrupt
        self.p_disrupt = 0.
        try:
            super()._travel(i,j)
        finally:
            self.p_disrupt = probability
        if j >= 0:
            self._schedule(self.nominal[i]+self.gates.epsilon,"overdue",i,self.leg[i])
        self.severe[i] = self.dragged[i] = self.congested[i] = False
        self.effective_speed[i] = self.speeds[i]
        self.route_map[i] = -1
        # Choose a separated parking point inside the assembly disk, close to
        # this approach. Robots stop as soon as they enter the physical disk.
        if j < 0:
            self.goal[i]=self.depots[i]
            self._route(i,-1)
            return
        xy = self.tasks[j]
        slots = xy + .45*np.array([(math.cos(a),math.sin(a)) for a in np.arange(8)*math.pi/4])
        occupied = [self.goal[r] for r in self._members[j] if r != i]
        choices = [s for s in slots if self.world.clear(s) and all(math.dist(s,p) > .39 for p in occupied)]
        self.goal[i] = min(choices, key=lambda s: math.dist(s,self.position[i])) if choices else xy
        self._route(i, -1)

    def _route(self,i,index):
        nav = self.world if index < 0 else self.alternates[index]
        points, length = nav.trajectory(self.position[i], self.goal[i])
        # Remove collinear grid vertices, retaining every change of direction.
        if len(points) > 2:
            step = np.diff(points,axis=0)
            direction = step / np.maximum(1e-12,np.linalg.norm(step,axis=1,keepdims=True))
            keep = np.r_[True,np.max(np.abs(np.diff(direction,axis=0)),axis=1)>1e-6,True]
            points = points[keep]
        self.routes[i] = points
        self.cursors[i] = min(1,len(points)-1)
        self.route_map[i] = index
        return float(length[-1])

    def _remaining_length(self,i):
        p = self.routes[i]
        idx = self.cursors[i]
        return math.dist(self.position[i],p[idx]) + float(np.linalg.norm(np.diff(p[idx:],axis=0),axis=1).sum())

    def _update_eta(self):
        for i in np.flatnonzero(self.status == "travel"):
            self.arrival[i] = self.t + max(0.,self._remaining_length(i)-.30)/max(.08,self.effective_speed[i])
            self.regime[i] = 1 if self.severe[i] else (0 if self.congested[i] else -1)
        self._graph_geometry = None

    def _control(self):
        p = self.p
        xy = self.position
        travel = (self.status == "travel") | (self.status == "returning")
        desired = np.zeros((self.n_agents,2))
        speed = self.speeds.copy()
        in_drag = np.zeros(self.n_agents,bool)
        for h in self.drag:
            in_drag |= _inside(xy,h["rect"])
        in_drag &= travel
        speed[in_drag] *= .35
        for i in np.flatnonzero(in_drag != self.dragged):
            self._log("drag_enter" if in_drag[i] else "drag_exit",agent=int(i),task=int(self.commitment[i]))
        self.dragged = in_drag
        self.severe |= in_drag
        for i in np.flatnonzero(travel):
            # A robot sees the changed gate locally. Public planning graphs
            # always use the fixed static map, never remote obstacle observations.
            if self.block >= 0 and self.route_map[i] != self.block:
                rect = GATES[self.world.layout][self.block]
                near = np.linalg.norm(np.maximum(np.abs(xy[i]-rect[:2])-rect[2:],0.))
                if near <= self.view_radius:
                    old = self._remaining_length(i)
                    if not _inside(xy[i],rect,self.world.inflation):
                        new = self._route(i,self.block)
                        if new > old+.5:
                            self.severe[i] = True
                            self._log("block_detour",agent=int(i),task=int(self.commitment[i]),index=self.block,
                                      old_route_m=old,new_route_m=new)
            elif self.route_map[i] >= 0 and self.block != self.route_map[i]:
                rect = GATES[self.world.layout][self.route_map[i]]
                if np.linalg.norm(np.maximum(np.abs(xy[i]-rect[:2])-rect[2:],0.)) <= self.view_radius:
                    self._route(i,-1)
            route = self.routes[i]
            while self.cursors[i] < len(route)-1 and math.dist(xy[i],route[self.cursors[i]]) < .09:
                self.cursors[i] += 1
            delta = route[self.cursors[i]]-xy[i]
            norm = np.linalg.norm(delta)
            desired[i] = delta * min(4.,speed[i]/max(1e-9,norm))
        diff = xy[:,None,:]-xy[None,:,:]
        dist = np.linalg.norm(diff,axis=2)
        close = (dist < .85) & (dist > 1e-8)
        ahead = (diff*desired[:,None,:]).sum(axis=2) < 0
        # Movers yield to stationary bodies and to lower-ID moving robots.
        priority = (~travel)[None,:] | (np.arange(self.n_agents)[:,None] > np.arange(self.n_agents))
        yield_now = travel & (close & ahead & priority).any(axis=1)
        for i in np.flatnonzero(yield_now != self.congested):
            passage = any(_inside(xy[i],rect,1.) for rect in GATES[self.world.layout])
            self._log("yield_begin" if yield_now[i] else "yield_end",agent=int(i),
                      task=int(self.commitment[i]),peers=np.flatnonzero(close[i] & ahead[i] & priority[i]).tolist(),
                      in_gate_approach=bool(passage),xy=xy[i].tolist())
        self.congested = yield_now
        desired[yield_now] *= .50
        # A deterministic starboard sidestep permits reciprocal passage at corners.
        unit = desired/np.maximum(1e-7,np.linalg.norm(desired,axis=1,keepdims=True))
        desired[yield_now] += .45*np.column_stack((unit[:,1],-unit[:,0]))[yield_now]
        strength = np.where(close, .8*np.maximum(0,.70-dist)/(.70-2*RADIUS), 0.)
        desired[travel] += ((strength/np.maximum(.01,dist))[:,:,None]*diff).sum(axis=1)[travel]
        # Waiting robots continue to park deeper inside the disk to free the
        # boundary for arriving peers; executing robots hold their measured pose.
        for i in np.flatnonzero(self.status == "waiting"):
            target = self.goal[i]-xy[i]
            desired[i] = target*min(2.,.45/max(.001,np.linalg.norm(target)))
        norm = np.linalg.norm(desired,axis=1)
        desired *= np.minimum(1.,speed/np.maximum(norm,1e-7))[:,None]
        self.effective_speed = speed*np.where(yield_now,.5,1.)
        self._commands = desired

    def _presence(self):
        active = self.commitment >= 0
        inside = active & (np.linalg.norm(self.position-self.tasks[np.maximum(self.commitment,0)],axis=1) <= ASSEMBLY)
        for k, crew in list(self.crew.items()):
            if not inside[crew].all():
                self._log("presence_interruption",task=int(k),crew=crew)
                self.started[k] = np.inf
                self.status[crew] = "waiting"
                self.wait_start[crew] = self.t
                del self.crew[k]
        for i in np.flatnonzero((self.status == "waiting") & ~inside):
            k = self.commitment[i]
            self._stop_wait(i,True)
            self.status[i] = "travel"
            self.arrived_traits[k] -= self.skills[i]
            self._route(i,self.route_map[i])
            self._log("leave_disk",agent=int(i),task=int(k))
        for i in np.flatnonzero((self.status == "travel") & inside):
            k = self.commitment[i]
            self.arrived_traits[k] += self.skills[i]
            self.status[i] = "waiting"
            self.wait_start[i] = self.arrival[i] = self.t
            self._log("arrive",agent=int(i),task=int(k),xyz=self.xyz[i].tolist())
        ready = self.released & ~self.finished & np.all(self.arrived_traits>=self.requirements,axis=1)
        for k in np.flatnonzero(ready).tolist():
            if k not in self.crew:
                crew = sorted(i for i in self._members[k] if self.status[i]=="waiting")
                self._start(k)
                self.crew[k] = crew
            if self.t-self.started[k] >= self.durations[k]-1e-10:
                self._log("physical_service",task=int(k),crew=self.crew.pop(k),
                          sustained_s=float(self.t-self.started[k]),needed_s=float(self.durations[k]))
                self._handle("finish",(k,))

    def _sample(self):
        self.history.append(dict(time=self.t, xyz=self.xyz.tolist(), task=self.commitment.tolist(),
                                 status=self.status.tolist(), block_index=self.block,
                                 block_rect=GATES[self.world.layout][self.block] if self.block >= 0 else None,
                                 drag=[h["rect"] for h in self.drag], completed=np.flatnonzero(self.finished).tolist()))

    def _advance(self,end,break_for_dispatch=False):
        p, cid = self.p, self.client
        def deliver():
            # Exact channel/release timestamps; rigid motion is quantized at 1/hz.
            while self._queue and self._queue[0][0] <= self.t+1e-10:
                stamp,_,kind,args = heapq.heappop(self._queue)
                current, self.t = self.t, stamp
                self._handle(kind,args)
                self.t = current
        self._update_eta()
        deliver()
        end_tick = round(end*self.hz)
        while self.tick < end_tick:
            if self.tick % (self.hz//10) == 0:
                self._refresh_hazards()
                self._control()
            for body, vel in zip(self.bodies,self._commands):
                p.resetBaseVelocity(body,[*vel,0.],[0.,0.,0.],physicsClientId=cid)
            p.stepSimulation(physicsClientId=cid)
            self.tick += 1
            self.t = self.tick/self.hz
            self.xyz = np.asarray([p.getBasePositionAndOrientation(b,physicsClientId=cid)[0] for b in self.bodies])
            self.distance += np.linalg.norm(self.xyz[:,:2]-self.position,axis=1)
            self.position[:] = self.xyz[:,:2]
            contacts = p.getContactPoints(physicsClientId=cid)
            ground = sum(1 for c in contacts if self.floor in (c[1],c[2]))
            self.ground_contact_steps += ground
            self.contact_steps += len(contacts)-ground
            self._presence()
            if self.mode=="makespan" and self.finished.all():
                distance=np.linalg.norm(self.position-self.depots,axis=1)
                # Keep the actual physical pose. A displaced parked robot must return again.
                for i in np.flatnonzero((self.status=="home") & (distance>self.depot_radius)):
                    self.status[i]="returning"
                    self._route(i,-1)
                for i in np.flatnonzero((self.status=="returning") & (distance<=self.depot_radius)):
                    self.status[i]="home"
                    self._commands[i]=0.
                    self._log("physical_home",agent=int(i),distance=float(distance[i]))
                if np.all(self.status=="home"):
                    self.done=True
                    if self.tick%self.hz==0:self._sample()
                    break
            if self._queue and self._queue[0][0] <= self.t+1e-10:
                self._update_eta()
                deliver()
            if self.tick % self.hz == 0:
                self._refresh_hazards()
                self._sample()
        self.done = self.done or self.t >= self.limit
        self._update_eta()


def make_policy(name, weights=None, query_rule=None):
    if name in ("syncrev","actor"):
        if weights is None:
            raise ValueError("--weights requires a format-1 SyncRev actor .npz")
        from .numpy_policy import NumpySyncRevActor
        policy = NumpySyncRevActor(weights).act_env
    else:
        options = {"greedy":SyncGreedyBaseline,"pcfa":PCFAScreenBaseline,"voi":VoIGreedyBaseline}
        if name not in options:
            raise ValueError(f"unknown policy {name}")
        policy = options[name]()
    return QueryRuleWrapper(policy,query_rule) if query_rule else policy


def run_mission(seed, layout, policy="voi", *, weights=None, query_rule=None, **params):
    clock = time.perf_counter()
    actor = make_policy(policy,weights,query_rule)
    env = PhysicsEnv(seed,layout,**params)
    try:
        decisions = []
        while not env.done:
            tick = time.perf_counter()
            tasks, queries = actor(env)
            decisions.append(time.perf_counter()-tick)
            env.step(tasks, queries)
        metrics = env.metrics()
        metrics.update(total_travel_m=float(env.distance.sum()),contact_point_steps=env.contact_steps,
                       ground_contact_point_steps=env.ground_contact_steps,wall_sec=time.perf_counter()-clock,
                       yield_events=sum(e["kind"]=="yield_begin" for e in env.events),
                       gate_yield_events=sum(e["kind"]=="yield_begin" and e["in_gate_approach"] for e in env.events),
                       drag_events=sum(e["kind"]=="drag_enter" for e in env.events),
                       detour_events=sum(e["kind"]=="block_detour" for e in env.events))
        config = dict(seed=seed,layout=layout,n_agents=env.n_agents,n_tasks=env.n_tasks,horizon=env.horizon,
                      hz=env.hz,assembly_radius=ASSEMBLY,robot_radius=RADIUS,view_radius=env.view_radius,
                      query_budget=env.query_budget,comm_latency=env.comm_latency,policy=policy,query_rule=query_rule,
                      weights_sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest() if weights else None,
                      pybullet=metadata.version("pybullet"),numpy=np.__version__)
        modules = ["pybullet_eval","baselines","env","maps","belief","hgcm"]
        if weights:
            modules.append("numpy_policy")
        config["code_sha256"] = {k:hashlib.sha256(Path(__file__).with_name(k+".py").read_bytes()).hexdigest()
                                 for k in modules}
        return dict(config=config,metrics=metrics,decision_seconds=decisions,hazards=env.hazards,
                    walls=env.world.obstacles,species=[i%5 for i in range(env.n_agents)],colors=COLORS,
                    trajectories=env.history,events=env.events)
    finally:
        env.close()


def _seeds(x):
    seeds = []
    for part in x.split(","):
        if ".." in part:
            a,b = map(int,part.split(".."))
            if b < a:
                raise ValueError("descending seed range")
            seeds.extend(range(a,b+1))
        else:
            seeds.append(int(part))
    return seeds


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",default="301..320")
    cli.add_argument("--layouts",default="rooms,aisles")
    cli.add_argument("--policy",choices=("greedy","pcfa","voi","syncrev","actor"),default="voi")
    cli.add_argument("--weights",type=Path)
    cli.add_argument("--query-rule",choices=QueryRuleWrapper.MODES)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--n-agents",type=int,default=10)
    cli.add_argument("--n-tasks",type=int,default=16)
    cli.add_argument("--horizon",type=int,default=120)
    cli.add_argument("--hz",type=int,choices=(60,120),default=60)
    cli.add_argument("--query-budget",type=int,default=8)
    cli.add_argument("--comm-latency",type=float,default=1.)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    layouts = args.layouts.lower().split(",")
    for index, seed in enumerate(_seeds(args.seeds)):
        layout = layouts[index%len(layouts)]
        result = run_mission(seed,layout,args.policy,weights=args.weights,query_rule=args.query_rule,
                             n_agents=args.n_agents,n_tasks=args.n_tasks,horizon=args.horizon,hz=args.hz,
                             query_budget=args.query_budget,comm_latency=args.comm_latency)
        suffix = ("_"+args.query_rule) if args.query_rule else ""
        path = args.out / f"{args.policy}{suffix}_{layout}_{seed}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
        tmp.replace(path)
        print(json.dumps(dict(file=str(path),**result["metrics"])),flush=True)


if __name__ == "__main__":
    main()

