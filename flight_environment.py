"""Teacher-compatible cylinder environment and continuous collision checks.

Environment model adapted from sli-zju/Intelligent_Mobile_Robotics_Project.
The search, segment tests, and trajectory certificates are implemented here.
"""
from __future__ import annotations

import numpy as np


class FlightEnvironment:
    def __init__(self, obs_num=100, seed=0, cylinders=None, space_size=(20., 20., 5.)):
        self.space_size = tuple(float(x) for x in space_size)
        self.env_width, self.env_length, self.env_height = self.space_size
        if len(self.space_size) != 3 or min(self.space_size) <= 0:
            raise ValueError("space_size must contain three positive lengths")
        self.seed = seed
        self._rng = np.random.RandomState(seed)
        self._obs_num = int(obs_num)
        if cylinders is None:
            self.cylinders = self.generate_random_cylinders(
                self.space_size, self._obs_num, .1, .3,
                min(5., self.env_height), min(5., self.env_height))
        else:
            self.cylinders = np.asarray(cylinders, dtype=float).reshape(-1, 4)
            if (not np.isfinite(self.cylinders).all()
                    or np.any(self.cylinders[:, 2:] <= 0)):
                raise ValueError("Cylinder heights and radii must be positive and finite")

    def generate_random_cylinders(self, space_size, N, min_radius, max_radius,
                                  min_height, max_height, max_tries=100000):
        """Keep the teacher's uniform, non-overlapping sampling distribution.

        RandomState preserves np.random.seed(seed) legacy sampling order.
        No obstacles are removed near the start/goal; invalid maps are reported.
        """
        if N < 0:
            raise ValueError("Number of obstacles cannot be negative")
        X, Y, Z = space_size
        cylinders = []
        for _ in range(max_tries):
            if len(cylinders) == N:
                break
            r = self._rng.uniform(min_radius, max_radius)
            h = self._rng.uniform(min_height, min(max_height, Z))
            x = self._rng.uniform(r, X-r)
            y = self._rng.uniform(r, Y-r)
            if all(np.hypot(x-c[0], y-c[1]) >= r+c[3] for c in cylinders):
                cylinders.append([x, y, h, r])
        if len(cylinders) != N:
            raise RuntimeError("Cannot generate enough non-overlapping cylinders")
        return np.asarray(cylinders, dtype=float).reshape(-1, 4)

    def is_outside(self, point):
        p = np.asarray(point, dtype=float)
        return bool(p.shape != (3,) or not np.isfinite(p).all()
                    or np.any(p < 0) or np.any(p > self.space_size))

    def is_collide(self, point, epsilon=.2):
        p = np.asarray(point, dtype=float)
        c = self.cylinders
        if not len(c):
            return False
        d2 = np.sum((c[:, :2]-p[:2])**2, axis=1)
        return bool(np.any((p[2] >= 0) & (p[2] <= c[:, 2])
                           & (d2 <= (c[:, 3]+epsilon)**2)))

    def segment_is_safe(self, a, b, epsilon=.2):
        """Analytic finite-cylinder test; tangency counts as collision.

        Clip the segment parameter to each cylinder's vertical interval, then
        minimize squared XY distance on that interval. Testing endpoints alone
        cannot detect a segment passing through a thin obstacle.
        """
        a, b = np.asarray(a, float), np.asarray(b, float)
        if self.is_outside(a) or self.is_outside(b):
            return False
        c = self.cylinders
        if not len(c):
            return True
        d = b-a
        lo, hi = np.zeros(len(c)), np.ones(len(c))
        if abs(d[2]) < 1e-15:
            active = (a[2] >= 0) & (a[2] <= c[:, 2])
        else:
            t0, t1 = -a[2]/d[2], (c[:, 2]-a[2])/d[2]
            lo = np.maximum(0., np.minimum(t0, t1))
            hi = np.minimum(1., np.maximum(t0, t1))
            active = lo <= hi
        den = float(d[:2] @ d[:2])
        if den < 1e-25:
            t = lo
        else:
            t = np.clip((c[:, :2]-a[:2]) @ d[:2]/den, lo, hi)
        near = a[:2]+t[:, None]*d[:2]
        dist2 = np.sum((near-c[:, :2])**2, axis=1)
        # A tiny guard keeps later conservative certificates away from tangency.
        hit = active & (dist2 <= (c[:, 3]+epsilon+1e-9)**2)
        return not bool(np.any(hit))

    def bezier_is_safe(self, controls, epsilon=.2, max_depth=22):
        """Conservative continuous-time certificate using de Casteljau splits.

        A curve stays inside the convex hull of its control points. An AABB
        enclosing that hull is used for boundary/radial cylinder separation.
        Unresolved boxes at the depth limit are rejected, never accepted.
        """
        controls = np.asarray(controls, float)
        if controls.shape != (6, 3) or not np.isfinite(controls).all():
            return False
        c = self.cylinders
        limits = np.asarray(self.space_size)
        stack = [(controls, 0)]
        while stack:
            q, depth = stack.pop()
            low, high = q.min(axis=0), q.max(axis=0)
            inside = bool(np.all(low >= -1e-11) and np.all(high <= limits+1e-11))
            if len(c):
                d = np.maximum(np.maximum(low[:2]-c[:, :2],
                                          c[:, :2]-high[:2]), 0.)
                possible = ((low[2] <= c[:, 2]) & (high[2] >= 0)
                            & (np.sum(d*d, axis=1) <= (c[:, 3]+epsilon)**2))
                separated = not bool(np.any(possible))
            else:
                separated = True
            if inside and separated:
                continue
            if depth >= max_depth:
                return False
            levels = [q]
            for _ in range(5):
                levels.append((levels[-1][:-1]+levels[-1][1:])*.5)
            midpoint = levels[-1][0]
            if self.is_outside(midpoint) or self.is_collide(midpoint, epsilon):
                return False
            left = np.array([v[0] for v in levels])
            right = np.array([v[-1] for v in levels[::-1]])
            stack.append((right, depth+1))
            stack.append((left, depth+1))
        return True

    def plot_cylinders(self, path=None, *, show=True, ax=None):
        """Compatible entry point, extended to let main show both figures once."""
        import matplotlib.pyplot as plt
        if ax is None:
            fig = plt.figure(figsize=(8.2, 6.4))
            ax = fig.add_subplot(111, projection="3d")
        else:
            fig = ax.figure
        theta = np.linspace(0, 2*np.pi, 16)
        for cx, cy, h, r in self.cylinders:
            th, z = np.meshgrid(theta, [0., h])
            ax.plot_surface(cx+r*np.cos(th), cy+r*np.sin(th), z,
                            color="#8cb9cb", alpha=.35, linewidth=0, shade=True)
        if path is not None:
            p = np.asarray(path)
            ax.plot(*p.T, color="#225b9c", lw=2, marker="o", ms=3,
                    label="Planned path")
            ax.scatter(*p[0], c="#14864d", s=60, label="Start", depthshade=False)
            ax.scatter(*p[-1], c="#d33e36", s=65, marker="*", label="Goal",
                       depthshade=False)
            ax.legend(loc="upper left", fontsize=8)
        ax.set(xlim=(0, self.env_width), ylim=(0, self.env_length),
               zlim=(0, self.env_height), xlabel="x (m)", ylabel="y (m)",
               zlabel="z (m)", title="Collision-free 3D path")
        self.set_axes_equal(ax)
        ax.view_init(elev=26, azim=-63)
        fig.tight_layout()
        if show:
            plt.show()
        return fig, ax

    def set_axes_equal(self, ax):
        # Correct physical proportions without extending the valid z limits.
        ax.set_box_aspect(self.space_size)
