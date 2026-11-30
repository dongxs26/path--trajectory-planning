"""Original 26-neighbour A* and ordered-visibility DAG path shortening."""
from __future__ import annotations

import heapq
import itertools
import math
from time import perf_counter

import numpy as np


class PlanningError(RuntimeError):
    pass


class InvalidEndpointError(PlanningError):
    pass


def path_length(path):
    p = np.asarray(path, float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


class AStarPlanner:
    """Shortest path on a collision-checked finite 26-neighbour graph.

    Non-grid endpoints are virtual vertices connected to the surrounding cell
    corners by safe segments. The graph optimum is not a continuous-space
    global optimum. `raw_path` retains the graph solution for comparison.
    """
    def __init__(self, env, start, goal, resolution=.5, epsilon=.2):
        self.env = env
        self.start, self.goal = np.asarray(start, float), np.asarray(goal, float)
        self.resolution, self.epsilon = float(resolution), float(epsilon)
        if not math.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError("resolution must be positive and finite")
        if not math.isfinite(self.epsilon) or self.epsilon < 0:
            raise ValueError("epsilon must be nonnegative and finite")
        self.raw_path = None
        self.stats = {}
        self._edges = {}

    def _validate(self):
        for label, p in [("start", self.start), ("goal", self.goal)]:
            if self.env.is_outside(p):
                raise InvalidEndpointError(f"{label} is outside the environment or invalid")
            if self.env.is_collide(p, self.epsilon+1e-9):
                raise InvalidEndpointError(f"{label} collides with an inflated cylinder")

    def _prepare_grid(self):
        axes = []
        for size in self.env.space_size:
            axis = np.arange(int(np.floor(size/self.resolution))+1)*self.resolution
            if abs(axis[-1]-size) > 1e-10:
                axis = np.append(axis, size)
            else:
                axis[-1] = size
            axes.append(axis)
        self.axes = axes
        self.shape = tuple(len(a) for a in axes)
        self.full_height = bool(np.all(self.env.cylinders[:, 2] >= self.env.env_height))
        # Vectorized occupancy is shared by all layers for full-height pillars.
        xy = np.stack(np.meshgrid(axes[0], axes[1], indexing="ij"), axis=-1)
        c = self.env.cylinders
        self.valid = np.ones(self.shape, dtype=bool)
        for cx, cy, h, r in c:
            free = np.sum((xy-[cx, cy])**2, axis=-1) > (r+self.epsilon+1e-9)**2
            self.valid &= (free[:, :, None] | (axes[2][None, None, :] > h))

    def _point(self, node):
        if node == "s":
            return self.start
        if node == "g":
            return self.goal
        return np.array([self.axes[k][node[k]] for k in range(3)])

    def _corners(self, point):
        indices = []
        for axis, x in zip(self.axes, point):
            hi = min(int(np.searchsorted(axis, x)), len(axis)-1)
            if abs(axis[hi]-x) < 1e-10:
                indices.append([hi])
            else:
                indices.append([max(0, hi-1), hi])
        return [v for v in itertools.product(*indices)
                if self.valid[v] and self.env.segment_is_safe(
                    point, self._point(v), self.epsilon)]

    def _safe_edge(self, a, b):
        if self.full_height:
            # XY collision geometry is independent of z for full-height pillars.
            key = tuple(sorted((a[:2], b[:2])))
        else:
            key = tuple(sorted((a, b)))
        if key not in self._edges:
            self._edges[key] = self.env.segment_is_safe(
                self._point(a), self._point(b), self.epsilon)
        return self._edges[key]

    def plan(self, shorten=True):
        started = perf_counter()
        self._edges.clear()
        self.raw_path = None
        self.stats = {}
        self._validate()
        if np.array_equal(self.start, self.goal):
            self.raw_path = self.start[None, :].copy()
            self.stats = dict(search_seconds=perf_counter()-started,
                              shortening_seconds=0., planning_seconds=perf_counter()-started,
                              expanded_nodes=0, raw_length_m=0., path_length_m=0.,
                              raw_points=1, path_points=1, edge_checks=0)
            return self.raw_path.copy()
        self._prepare_grid()
        start_nodes, goal_nodes = self._corners(self.start), set(self._corners(self.goal))
        if not start_nodes or not goal_nodes:
            raise PlanningError("No safe connection between endpoint and grid corners")
        moves = [d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)]
        counter = itertools.count()
        heap = [(float(np.linalg.norm(self.goal-self.start)), 0., next(counter), "s")]
        best, parent, closed = {"s": 0.}, {}, set()
        expanded = 0
        while heap:
            _, cost, _, node = heapq.heappop(heap)
            if node in closed or cost > best.get(node, math.inf)+1e-12:
                continue
            if node == "g":
                break
            closed.add(node)
            expanded += 1
            if node == "s":
                neighbours = start_nodes
            else:
                neighbours = []
                if node in goal_nodes:
                    neighbours.append("g")
                for d in moves:
                    nb = (node[0]+d[0], node[1]+d[1], node[2]+d[2])
                    if (all(0 <= nb[k] < self.shape[k] for k in range(3))
                            and self.valid[nb] and nb not in closed
                            and self._safe_edge(node, nb)):
                        neighbours.append(nb)
            p = self._point(node)
            for nb in neighbours:
                pn = self._point(nb)
                candidate = cost+float(np.linalg.norm(pn-p))
                if candidate+1e-12 < best.get(nb, math.inf):
                    best[nb], parent[nb] = candidate, node
                    h = float(np.linalg.norm(pn-self.goal))
                    heapq.heappush(heap, (candidate+h, candidate, next(counter), nb))
        else:
            raise PlanningError("No collision-free path in the specified grid graph")
        nodes = ["g"]
        while nodes[-1] != "s":
            nodes.append(parent[nodes[-1]])
        raw = np.array([self._point(n) for n in nodes[::-1]])
        # Virtual endpoints may coincide with grid vertices.
        keep = np.r_[True, np.linalg.norm(np.diff(raw, axis=0), axis=1) > 1e-12]
        self.raw_path = raw[keep]
        search_time = perf_counter()-started
        t = perf_counter()
        path = self.shorten_path(self.raw_path) if shorten else self.raw_path.copy()
        shortcut_time = perf_counter()-t
        self.stats = dict(search_seconds=search_time, shortening_seconds=shortcut_time,
                          planning_seconds=search_time+shortcut_time,
                          expanded_nodes=expanded, raw_length_m=path_length(self.raw_path),
                          path_length_m=path_length(path), raw_points=len(self.raw_path),
                          path_points=len(path), edge_checks=len(self._edges))
        return path

    def shorten_path(self, raw):
        """Shortest path in the forward visibility DAG over ALL raw vertices."""
        n = len(raw)
        cost, parent = np.full(n, np.inf), np.full(n, -1, dtype=int)
        cost[0] = 0.
        for j in range(1, n):
            for i in range(j):
                candidate = cost[i]+float(np.linalg.norm(raw[j]-raw[i]))
                if candidate+1e-12 < cost[j] and self.env.segment_is_safe(
                        raw[i], raw[j], self.epsilon):
                    cost[j], parent[j] = candidate, i
        if n > 1 and parent[-1] < 0:
            raise PlanningError("Visibility graph lost an original safe edge")
        indices = [n-1]
        while indices[-1] > 0:
            indices.append(int(parent[indices[-1]]))
        return raw[indices[::-1]].copy()
