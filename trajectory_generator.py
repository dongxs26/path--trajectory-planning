"""C2 quintic Hermite interpolation with conservative Bezier certificates."""
from __future__ import annotations

from dataclasses import dataclass
from math import comb, factorial
from time import perf_counter

import numpy as np


@dataclass
class Trajectory:
    waypoints: np.ndarray
    knot_times: np.ndarray
    coefficients: np.ndarray  # (pieces, 6, 3), power basis in u in [0,1]
    controls: np.ndarray      # (pieces, 6, 3), equivalent Bezier controls
    velocity_scale: float
    stats: dict

    def evaluate(self, times, derivative=0):
        if derivative not in (0, 1, 2, 3):
            raise ValueError("derivative must be 0, 1, 2 or 3")
        t = np.atleast_1d(np.asarray(times, float))
        if (not np.isfinite(t).all() or np.any(t < -1e-10)
                or np.any(t > self.knot_times[-1]+1e-10)):
            raise ValueError("Evaluation times lie outside the trajectory")
        if len(self.waypoints) == 1:
            return (np.tile(self.waypoints[0], (len(t), 1)) if derivative == 0
                    else np.zeros((len(t), 3)))
        idx = np.clip(np.searchsorted(self.knot_times, t, side="right")-1,
                      0, len(self.coefficients)-1)
        T = np.diff(self.knot_times)[idx]
        u = np.clip((t-self.knot_times[idx])/T, 0, 1)
        result = np.zeros((len(t), 3))
        for k in range(derivative, 6):
            factor = factorial(k)/factorial(k-derivative)
            result += self.coefficients[idx, k]*((factor*u**(k-derivative)
                                                  /T**derivative)[:, None])
        return result

    def sample(self, dt=.02):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        duration = float(self.knot_times[-1])
        times = np.unique(np.r_[np.arange(0., duration, dt), self.knot_times])
        return times, self.evaluate(times), self.evaluate(times, 1), self.evaluate(times, 2)

    def join_errors(self):
        errors = [0., 0., 0.]
        for i in range(len(self.coefficients)-1):
            for d in range(3):
                left = sum(factorial(k)/factorial(k-d)*self.coefficients[i, k]
                           for k in range(d, 6))/np.diff(self.knot_times)[i]**d
                right = factorial(d)*self.coefficients[i+1, d]/np.diff(self.knot_times)[i+1]**d
                errors[d] = max(errors[d], float(np.linalg.norm(left-right)))
        return errors

    def jerk_squared_integral(self):
        total = 0.
        for c, T in zip(self.coefficients, np.diff(self.knot_times)):
            d = np.array([6*c[3], 24*c[4], 60*c[5]])
            total += sum(float(d[i] @ d[j])/(i+j+1)
                         for i in range(3) for j in range(3))/T**5
        return float(total)


class TrajectoryGenerator:
    def __init__(self, env, nominal_speed=1., min_segment_time=.25, epsilon=.2):
        self.env = env
        self.nominal_speed = float(nominal_speed)
        self.min_segment_time = float(min_segment_time)
        self.epsilon = float(epsilon)
        if (not np.isfinite([self.nominal_speed, self.min_segment_time, self.epsilon]).all()
                or self.nominal_speed <= 0 or self.min_segment_time <= 0 or self.epsilon < 0):
            raise ValueError("Speed/time must be positive and margin nonnegative")

    @staticmethod
    def _build(points, durations, velocities):
        coeffs, controls = [], []
        for i, T in enumerate(durations):
            c = np.zeros((6, 3))
            c[0], c[1] = points[i], velocities[i]*T
            D = points[i+1]-c[0]-c[1]
            E = velocities[i+1]*T-c[1]
            c[3], c[4], c[5] = 10*D-4*E, -15*D+7*E, 6*D-3*E
            # Accelerations at every knot are zero; velocities are shared.
            b = np.array([sum(comb(j, k)/comb(5, k)*c[k] for k in range(j+1))
                          for j in range(6)])
            coeffs.append(c)
            controls.append(b)
        return np.asarray(coeffs), np.asarray(controls)

    def generate(self, path):
        started = perf_counter()
        p = np.asarray(path, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
            raise ValueError("path must be a nonempty finite N x 3 array")
        if any(self.env.is_outside(x) or self.env.is_collide(x, self.epsilon) for x in p):
            raise ValueError("Path contains invalid waypoints")
        p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-12]]
        if not all(self.env.segment_is_safe(a, b, self.epsilon) for a, b in zip(p[:-1], p[1:])):
            raise ValueError("Path contains an unsafe segment")
        if len(p) == 1:
            return Trajectory(p, np.array([0.]), np.empty((0, 6, 3)),
                              np.empty((0, 6, 3)), 0.,
                              dict(trajectory_seconds=perf_counter()-started,
                                   safety_certified=True, certificate_attempts=0,
                                   duration_s=0., waypoint_error_m=0.,
                                   join_position_error_m=0., join_velocity_error=0.,
                                   join_acceleration_error=0., jerk_squared_integral=0.,
                                   velocity_scale=0., fallback_stop_at_knots=False))
        durations = np.maximum(np.linalg.norm(np.diff(p, axis=0), axis=1)/self.nominal_speed,
                               self.min_segment_time)
        knots = np.r_[0., np.cumsum(durations)]
        v = np.zeros_like(p)
        if len(p) > 2:
            v[1:-1] = (p[2:]-p[:-2])/(durations[:-1]+durations[1:])[:, None]
        # Deterministic backtracking, then an explicit safe stop-at-knots fallback.
        for attempt, scale in enumerate([.5**k for k in range(13)]+[0.], start=1):
            coeffs, controls = self._build(p, durations, v*scale)
            if all(self.env.bezier_is_safe(b, self.epsilon) for b in controls):
                break
        else:
            raise RuntimeError("Unable to certify trajectory; refusing to return unsafe output")
        traj = Trajectory(p, knots, coeffs, controls, scale, {})
        error = float(np.linalg.norm(traj.evaluate(knots)-p, axis=1).max())
        joins = traj.join_errors()
        traj.stats = dict(trajectory_seconds=perf_counter()-started,
                          safety_certified=True, certificate_attempts=attempt,
                          duration_s=float(knots[-1]), waypoint_error_m=error,
                          join_position_error_m=joins[0], join_velocity_error=joins[1],
                          join_acceleration_error=joins[2],
                          jerk_squared_integral=traj.jerk_squared_integral(),
                          velocity_scale=scale, fallback_stop_at_knots=scale == 0.)
        return traj
