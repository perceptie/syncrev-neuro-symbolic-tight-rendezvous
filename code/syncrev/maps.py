"""Continuous arena, eight-connected grid metric and exact batched distances."""
from functools import lru_cache
import heapq
import math
import numpy as np

try:
    from pyastar2d import astar_path
except ImportError:
    astar_path = None

LAYOUTS = {
    "open": (),
    "rooms": ((5.6, 4.8, .35, 3.2), (5.6, 13.6, .35, 1.2),
              (10.4, 2.4, .35, 1.2), (10.4, 10.4, .35, 3.2)),
    "aisles": ((4.8, 6.4, .4, 4.4), (8., 10., .4, 4.), (11.2, 5.6, .4, 3.6)),
}
ROOT2 = math.sqrt(2)
def octile(delta):
    return delta.max(axis=-1) + (ROOT2 - 1) * delta.min(axis=-1)


class GridMap:
    """Geometry in metres. Off-grid endpoints use visible nearest-node connectors.

    Default multi_room tiles the Rooms obstacles 2x2 in a 32 m arena, using
    a 0.8 m grid. Each layout has 40 cells per side. size rescales the arena.
    """
    def __init__(self, layout="open", size=None):
        if layout not in (*LAYOUTS, "multi_room"):
            raise ValueError(f"unknown layout {layout}")
        self.layout = layout
        tiles = 2 if layout == "multi_room" else 1
        self.size = float(16 * tiles if size is None else size)
        if not 0 < self.size < np.inf:
            raise ValueError("size must be finite and positive")
        scale = self.size / (16 * tiles)
        self.grid, self.inflation = self.size / 40, .28 * scale
        base = LAYOUTS["rooms" if tiles == 2 else layout]
        self.obstacles = tuple(((x + 16*i)*scale, (y + 16*j)*scale, w*scale, h*scale)
                               for i in range(tiles) for j in range(tiles) for x,y,w,h in base)
        axis = np.arange(1, 40)
        coords = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
        xy = coords * self.grid
        free = np.ones(len(xy), bool)
        for x,y,w,h in self.obstacles:
            free &= (abs(xy[:,0]-x) > w+self.inflation) | (abs(xy[:,1]-y) > h+self.inflation)
        self.ij, self.points = coords[free], xy[free]
        self.index = np.full((41,41), -1, int)
        self.index[tuple(self.ij.T)] = np.arange(len(self.ij))
        self.weights = np.where(self.index >= 0, 1., np.inf).astype("float32")
        self._neighbors = None
        self._hierarchy = None
        self._apsp = None
        self._grid_route = lru_cache(maxsize=8192)(self._plan)

    @property
    def corridor_graph(self):
        from .gate_graph import GateGraph
        if not hasattr(self, "_gates"):
            self._gates = GateGraph(self)
        return self._gates

    def clear(self, point):
        x,y = point
        return (min(x, y, self.size-x, self.size-y) > self.inflation and
                not any(abs(x-a) <= w+self.inflation and abs(y-b) <= h+self.inflation
                        for a,b,w,h in self.obstacles))

    def _visible(self, a, b):
        """Closed-segment intersection against inflated closed rectangles."""
        for x,y,w,h in self.obstacles:
            near, far = 0., 1.
            for u,v,lo,hi in zip(a,b,(x-w-self.inflation,y-h-self.inflation),
                                  (x+w+self.inflation,y+h+self.inflation)):
                if abs(v-u) < 1e-14:
                    if u < lo or u > hi:
                        near, far = 1., 0.
                        break
                else:
                    t, s = (lo-u)/(v-u), (hi-u)/(v-u)
                    near, far = max(near,min(t,s)), min(far,max(t,s))
            if near <= far:
                return False
        return True

    def nodes(self, points):
        xy = np.asarray(points, dtype=float).reshape(-1, 2)
        if not np.all(np.isfinite(xy)) or np.any((xy <= self.inflation) | (xy >= self.size-self.inflation)):
            raise ValueError("endpoint outside navigable arena")
        ij = np.rint(xy / self.grid).astype(int)
        nodes = self.index[tuple(ij.T)].copy()
        for i in np.flatnonzero((nodes < 0) | (abs(xy-ij*self.grid).max(axis=1) > 1e-10)):
            if not self.clear(xy[i]):
                raise ValueError("endpoint in inflated obstacle")
            if nodes[i] >= 0 and self._visible(xy[i], self.points[nodes[i]]):
                continue
            for n in np.argsort(((self.points-xy[i])**2).sum(axis=1), kind="stable"):
                if self._visible(xy[i], self.points[n]):
                    nodes[i] = n
                    break
            else:
                raise ValueError("no visible grid connector")
        return nodes

    def _graph(self):
        if self._neighbors is None:
            graph = [[] for _ in self.ij]
            for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
                x,y = self.ij.T
                other = self.index[x+dx,y+dy]
                valid = other >= 0
                if dx and dy:
                    valid &= (self.index[x+dx,y]>=0) & (self.index[x,y+dy]>=0)
                weight = math.hypot(dx,dy)
                for u in np.flatnonzero(valid).tolist():
                    v = int(other[u])
                    graph[u].append((v,weight))
                    graph[v].append((u,weight))
            self._neighbors = graph
        return self._neighbors

    def _plan(self, a, b):
        if a == b:
            return (a,)
        start, goal = self.ij[a], self.ij[b]
        # First try either canonical octile path (diagonal then axial or reverse).
        s = np.sign(goal-start)
        diag = min(abs(goal-start))
        for bend in (start+s*diag, goal-s*diag):
            # A diagonal must clear both side cells at every grid corner.
            path = [a]
            for p,q in ((start,bend),(bend,goal)):
                count = int(max(abs(q-p)))
                if not count:
                    continue
                d = np.sign(q-p)
                cells = p+np.arange(1,count+1)[:,None]*d
                x,y = cells.T
                ids = self.index[x,y]
                if (np.any(ids<0) or (all(d) and (np.any(self.index[x-d[0],y]<0)
                                                     or np.any(self.index[x,y-d[1]]<0)))):
                    break
                path.extend(ids.tolist())
            else:
                return tuple(path)
        if astar_path is not None:
            # pyastar2d diagonal costs differ across backends. Accept only a
            # legal path attaining the octile lower bound, otherwise run A*.
            path = astar_path(self.weights, tuple(start), tuple(goal), allow_diagonal=True)
            if path is not None:
                d = np.diff(path, axis=0)
                legal = ((self.index[path[:-1,0],path[1:,1]]>=0) &
                         (self.index[path[1:,0],path[:-1,1]]>=0)).all()
                if legal and abs(np.linalg.norm(d,axis=1).sum()-octile(abs(goal-start))) < 1e-8:
                    return tuple(self.index[tuple(path.T)].tolist())
        graph = self._graph()
        h = octile(abs(self.ij-goal))
        dist, prev = {a:0.}, {}
        queue = [(h[a],0.,a)]
        while queue:
            _, cost, u = heapq.heappop(queue)
            if cost != dist[u]:
                continue
            if u == b:
                path = [u]
                while u != a:
                    u = prev[u]
                    path.append(u)
                return tuple(reversed(path))
            for v,w in graph[u]:
                alt = cost+w
                if alt < dist.get(v,np.inf)-1e-12:
                    dist[v], prev[v] = alt,u
                    heapq.heappush(queue,(alt+h[v],alt,v))
        raise ValueError("disconnected grid")

    def route(self, start, goal):
        a,b = self.nodes([start,goal]).tolist()
        if np.array_equal(start,goal):
            return np.asarray([start],dtype=float)
        nodes = self._grid_route(min(a,b), max(a,b))
        path = self.points[list(nodes if a <= b else nodes[::-1])]
        return np.vstack(([start] if np.linalg.norm(start-path[0])>1e-10 else np.empty((0,2)),
                          path, [goal] if np.linalg.norm(goal-path[-1])>1e-10 else np.empty((0,2))))

    def distance(self, start, goal):
        return float(np.linalg.norm(np.diff(self.route(start,goal),axis=0),axis=1).sum())

    def trajectory(self, start, goal):
        """Waypoints and cumulative arclength for physically valid endpoints."""
        if self.layout=="open":
            # Collapse the canonical open-grid diagonal run and axial run.
            ax,ay = (round(float(x)/self.grid)*self.grid for x in start)
            bx,by = (round(float(x)/self.grid)*self.grid for x in goal)
            dx,dy = bx-ax,by-ay
            k = min(abs(dx),abs(dy))
            if (ax,ay) <= (bx,by):
                bend = ax+math.copysign(k,dx),ay+math.copysign(k,dy)
            else:
                bend = bx-math.copysign(k,dx),by-math.copysign(k,dy)
            xy = [start]
            length = [0.]
            for point in ((ax,ay),bend,(bx,by),goal):
                step = math.hypot(point[0]-xy[-1][0],point[1]-xy[-1][1])
                if step>1e-10:
                    xy.append(point)
                    length.append(length[-1]+step)
            return np.asarray(xy),np.asarray(length)
        path = self.route(start,goal)
        return path,np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]

    def _build_hierarchy(self):
        """Exact vertex elimination with nested-dissection order and clique fill."""
        graph = [dict(row) for row in self._graph()]
        order = []
        def dissect(nodes):
            if len(nodes) <= 12:
                order.extend(nodes.tolist())
                return
            coords = self.ij[nodes]
            axis = np.ptp(coords, axis=0).argmax()
            c = coords[:,axis]
            mid = (c.max()+c.min())//2
            dissect(nodes[c<mid])
            dissect(nodes[c>mid])
            order.extend(nodes[c==mid].tolist())
        dissect(np.arange(len(graph)))
        rows = []
        for u in order:
            row = graph[u]
            ids = np.fromiter(row, int)
            costs = np.fromiter(row.values(), float)
            rows.append((u,ids,costs))
            neighbors_and_costs = list(row.items())
            for i,(v,w) in enumerate(neighbors_and_costs):
                neighbors = graph[v]
                del neighbors[u]
                for k,other_cost in neighbors_and_costs[:i]:
                    via = w + other_cost
                    if via < neighbors.get(k,np.inf):
                        neighbors[k] = graph[k][v] = via
        self._hierarchy = rows

    def _batch_grid(self, a, b):
        if self.layout == "open":
            return octile(abs(self.ij[a,None]-self.ij[b])) * self.grid
        if self._apsp is not None:
            return self._apsp[a[:, None], b]
        # Precompute exact all-pairs grid distances once (<= 1521 nodes -> ~9 MB float64)
        # so repeated observation queries become O(1) array indexing.
        n = len(self.ij)
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import dijkstra
        except ImportError:
            dijkstra = None
        if dijkstra is not None:
            if not hasattr(self,"_csr"):
                graph = self._graph()
                ptr = np.cumsum([0]+[len(row) for row in graph])
                idx, val = zip(*(edge for row in graph for edge in row))
                self._csr = csr_matrix((val,idx,ptr), shape=(n,n))
            self._apsp = dijkstra(self._csr) * self.grid
            return self._apsp[a[:, None], b]
        if self._hierarchy is None:
            self._build_hierarchy()
        # Vectorized chunked elimination computes exact full APSP in ~0.3s once.
        apsp = np.empty((n, n), dtype=np.float64)
        chunk = 256
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            k = end - start
            d = np.full((n, k), np.inf, dtype=np.float64)
            d[np.arange(start, end), np.arange(k)] = 0.
            for u, ids, cost in self._hierarchy:
                d[ids] = np.minimum(d[ids], d[u] + cost[:, None])
            for u, ids, cost in reversed(self._hierarchy[:-1]):
                if ids.size:
                    np.minimum(d[u], (d[ids] + cost[:, None]).min(axis=0), out=d[u])
            apsp[start:end] = d.T * self.grid
        self._apsp = apsp
        return self._apsp[a[:, None], b]

    def distance_matrix(self, starts, goals=None):
        """Exact source-by-target lengths, including continuous connectors."""
        axy = np.asarray(starts,float).reshape(-1,2)
        bxy = axy if goals is None else np.asarray(goals,float).reshape(-1,2)
        a,b = self.nodes(axy), self.nodes(bxy)
        ua,ia = np.unique(a,return_inverse=True)
        ub,ib = np.unique(b,return_inverse=True)
        if len(ua)>len(ub):
            d = self._batch_grid(ub,ua).T
        else:
            d = self._batch_grid(ua,ub)
        answer = d[ia[:,None],ib] + np.linalg.norm(axy-self.points[a],axis=1)[:,None]
        answer += np.linalg.norm(bxy-self.points[b],axis=1)
        if np.any(abs(axy-self.points[a])>1e-10):
            answer[(axy[:,None,:]==bxy).all(axis=-1)] = 0.
        return answer

    def sample(self, rng, n):
        return self.points[rng.choice(len(self.points), n, replace=n>len(self.points))].copy()


@lru_cache(maxsize=12)
def get_map(layout="open", size=None):
    return GridMap(layout,size)

