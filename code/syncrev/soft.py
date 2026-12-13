"""C2 receiver and sender. Immutable notices and public paths are the only VoI inputs."""
from dataclasses import dataclass
from math import exp
import numpy as np

SOFT = {"softcritical","severe","voi","generic","learned_soft"}
@dataclass(frozen=True)
class Notice:
    time: float
    severe: bool
    age: float = 0.

def wait_s(notice, elapsed, generic=False):
    u = np.maximum(0., elapsed)
    if generic:
        return 28. * np.exp(-u/25.)
    if not notice.severe:
        return 3.25 * np.exp(-u/2.5)
    d = max(0., 25.-notice.age)
    return np.maximum(d-u,0.) + 33.5*np.exp(-np.maximum(u-d,0.)/20.)

def theta(rem, initial):
    return 2.+4.*(1.-rem/initial)

def score(notice, forecasts, generic):
    # Each pair is (elapsed seconds from observation to nominal gate arrival,
    # marginal route time when gate is forbidden); no simulator reference.
    return sum(max(0.,float(wait_s(notice,u,generic))-detour) for u,detour in forecasts)

class RouteCost:
    def __init__(self, graph):
        self.g = graph
        offsets,targets,weights,bits=graph.arrays
        self.sources=np.repeat(np.arange(len(offsets)-1),np.diff(offsets))
        self.edges=[np.where(bits==(1<<g))[0] for g in range(len(graph.segments))]
    def weights(self,a,hard,notes,start_time,speed,generic):
        offsets,targets,base,bits=self.g.arrays
        proximal=self.g.tree(hard,a)[0]
        costs=base.copy()
        for gate,note in notes.items():
            indices=self.edges[gate]
            u=start_time-note.time+proximal[self.sources[indices]]/speed
            costs[indices]+=speed*wait_s(note,u,generic)
        return [offsets,targets,costs,bits]
    def route(self, a,b,hard,notes,now,speed,generic):
        baseline=self.nominal(a,b,hard)
        if not any(g in notes for _,g in self.g.gates_on(baseline)): return baseline
        arrays=self.weights(a,hard,notes,now,speed,generic)
        h=self.g.tree(hard,b)[0]
        nodes=np.empty(len(h),np.int32)
        n=self.g.astar(len(h),*[x.ctypes.data for x in arrays],hard,a,b,h.ctypes.data,nodes.ctypes.data)
        if not n: raise ValueError("no finite soft route")
        route=tuple(nodes[:n].tolist())
        # Preserve nominal geometric tie breaking, including across different gate counts.
        def cost(path):
            value=0.
            for u,v in zip(path,path[1:]):
                seg=arrays[1][arrays[0][u]:arrays[0][u+1]]
                value+=arrays[2][arrays[0][u]+int(np.flatnonzero(seg==v)[0])]
            return value
        return baseline if cost(baseline)<=cost(route)+1e-9 else route
    def nominal(self,a,b,hard=0):
        if hard: return self.g.route(hard,a,b)
        nodes=self.g.world._grid_route(min(a,b),max(a,b))
        return nodes if a<=b else nodes[::-1]
    def distances(self,a,hard,notes,now,speed,generic):
        if not notes: return self.g.tree(hard,a)[0]
        arrays=self.weights(a,hard,notes,now,speed,generic)
        n=len(self.g.world.points)
        d=np.empty(n,np.float64); prev=np.empty(n,np.int32)
        self.g.native(n,*[x.ctypes.data for x in arrays],hard,a,d.ctypes.data,prev.ctypes.data)
        return d
    def forecasts(self,gate,teammates,known,now,generic):
        world=self.g.world
        for origin,destination,speed in teammates:
            a,b=world.nodes([origin,destination]).tolist()
            lead=float(np.linalg.norm(origin-world.points[a]))/speed
            route=self.route(a,b,0,known,now+lead,speed,generic) if known else self.nominal(a,b)
            crossing=next((k for k,g in self.g.gates_on(route) if g==gate),None)
            if crossing is None: continue
            xy=world.points[list(route)]
            prefix=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
            # Symmetric known costs used on both candidate routes from the same origin.
            base=self.distances(a,0,known,now+lead,speed,generic)[b] if known else prefix[-1]
            alt=self.distances(a,1<<gate,known,now+lead,speed,generic)[b]
            yield lead+prefix[crossing]/speed, max(0., (alt-base)/speed)

def public_peers(env, sender):
    for k in np.flatnonzero((env.commitment>=0)&~env.arrival_ack):
        if k!=sender:
            yield env._estimated_public(k),env.tasks[env.commitment[k]],env.speeds[k]

def tick_trajectory(env,i):
    import struct
    env.trajectory_hash.update(struct.pack("<idd",int(i),env.t,env.start_move[i]))
    env.trajectory_hash.update(np.ascontiguousarray(env.path[i],dtype="<f8").tobytes())

