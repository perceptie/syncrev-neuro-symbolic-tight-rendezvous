"""Public gate geometry with bypassable corridors and optional full-cut bridges."""
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np

# Grid coordinates. x is the west grid column of the cut. Bounds include y-midpoint.
GATES = {"rooms": ((14,0,4),(14,20,31),(26,9,18),(26,34,40)),
         "aisles": ((12,0,5),(12,27,34),(20,5,15),(20,35,40),(28,0,5),(28,23,32))}
class GateGraph:
    def __init__(self, world, segments=None, *, require_bypass=True):
        self.world=world
        self.segments=GATES[world.layout] if segments is None else segments
        self.edges={}
        offsets=[0]; targets=[]; costs=[]; masks=[]
        for u, row in enumerate(world._graph()):
            x,y=world.ij[u]
            for v,w in row:
                vx,vy=world.ij[v]
                g=next((k for k,(col,lo,hi) in enumerate(self.segments)
                        if min(x,vx)==col and max(x,vx)==col+1 and lo<=.5*(y+vy)<=hi),-1)
                if g>=0: self.edges[u,v]=g
                targets.append(v); costs.append(w*world.grid); masks.append(0 if g<0 else 1<<g)
            offsets.append(len(targets))
        self.arrays=[np.asarray(a,dtype=t) for a,t in zip((offsets,targets,costs,masks),
                                                        (np.int32,np.int32,np.float64,np.int32))]
        library=ctypes.CDLL(str(Path(__file__).with_name("gate_paths.so")))
        self.native=library.gate_tree
        self.astar=library.gate_astar
        self.astar.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*4+[ctypes.c_int]*3+[ctypes.c_void_p]*2
        self.astar.restype=ctypes.c_int
        self.route=lru_cache(maxsize=8192)(self._route)
        self.native.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*4+[ctypes.c_int]*2+[ctypes.c_void_p]*2
        self.native.restype=None
        self.tree=lru_cache(maxsize=1536)(self._tree)
        if require_bypass and not np.all(np.isfinite(self.tree((1<<len(self.segments))-1,0)[0])):
            raise ValueError("all gates shut disconnect navigable nodes")
    def _tree(self,mask,b):
        n=len(self.world.points)
        dist=np.empty(n,np.float64); nxt=np.empty(n,np.int32)
        self.native(n,*[a.ctypes.data for a in self.arrays],mask,b,dist.ctypes.data,nxt.ctypes.data)
        return dist,nxt
    def _route(self,mask,a,b):
        h,_=self.tree(mask,b)
        nodes=np.empty(len(h),np.int32)
        n=self.astar(len(h),*[v.ctypes.data for v in self.arrays],mask,a,b,h.ctypes.data,nodes.ctypes.data)
        if not n: raise ValueError("gate A* found no path")
        return tuple(nodes[:n].tolist())
    def gates_on(self,nodes):
        return [(i,self.edges[u,v]) for i,(u,v) in enumerate(zip(nodes,nodes[1:])) if (u,v) in self.edges]
