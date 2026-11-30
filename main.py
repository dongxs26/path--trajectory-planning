"""Run from the project root: python3 main.py (two figures)."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from flight_environment import FlightEnvironment
from path_planner import AStarPlanner, PlanningError
from trajectory_generator import TrajectoryGenerator

DEFAULT_SEED = 0
START = (1., 2., 0.)
GOAL = (18., 18., 3.)


def solve(env, start=START, goal=GOAL, resolution=.5):
    planner = AStarPlanner(env, start, goal, resolution)
    path = planner.plan()
    trajectory = TrajectoryGenerator(env).generate(path)
    times, positions, velocities, accelerations = trajectory.sample()
    c = env.cylinders
    sampled_clearance = float("inf")
    for cx, cy, h, r in c:
        active = (positions[:, 2] >= 0) & (positions[:, 2] <= h)
        if np.any(active):
            sampled_clearance = min(sampled_clearance, float(
                (np.linalg.norm(positions[active, :2]-[cx, cy], axis=1)-r).min()))
    metrics = {"seed": env.seed, "obstacle_count": len(c), "resolution_m": resolution,
               "start": list(start), "goal": list(goal), "safety_margin_m": .2,
               "nominal_speed_m_s": 1., "status": "success",
               **planner.stats, **trajectory.stats,
               "sampled_trajectory_length_m": float(np.linalg.norm(
                   np.diff(positions, axis=0), axis=1).sum()),
               "sampled_min_obstacle_clearance_m": (sampled_clearance
                                                       if np.isfinite(sampled_clearance) else None),
               "sampled_peak_speed_m_s": float(np.linalg.norm(velocities, axis=1).max()),
               "sampled_peak_acceleration_m_s2": float(np.linalg.norm(accelerations, axis=1).max()),
               "sample_step_s": .02}
    return planner, path, trajectory, metrics, (times, positions, velocities, accelerations)


def save_data(folder, env, planner, path, traj, metrics, samples):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for filename, values in [("path.csv", path), ("raw_path.csv", planner.raw_path),
                             ("waypoints.csv", np.c_[traj.knot_times, path])]:
        header = "t_s,x_m,y_m,z_m" if filename == "waypoints.csv" else "x_m,y_m,z_m"
        np.savetxt(folder/filename, values, delimiter=",", header=header, comments="", fmt="%.12g")
    t, p, v, a = samples
    np.savetxt(folder/"trajectory.csv", np.c_[t, p, v, a], delimiter=",",
               header="t_s,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,ax_m_s2,ay_m_s2,az_m_s2",
               comments="", fmt="%.12g")
    np.savez_compressed(folder/"trajectory_coefficients.npz", knot_times=traj.knot_times,
                        coefficients=traj.coefficients, bezier_controls=traj.controls)
    (folder/"environment.json").write_text(json.dumps(
        dict(seed=env.seed, space_size=env.space_size, cylinders=env.cylinders.tolist()),
        ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    (folder/"metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2,
                                                   allow_nan=False)+"\n", encoding="utf-8")


def plot_results(env, path, traj, samples):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 220})
    fig1, ax = env.plot_cylinders(path, show=False)
    t, p, _, _ = samples
    ax.plot(*p.T, color="#d36b24", lw=1.4, ls="--", label="C2 trajectory")
    ax.legend(loc="upper left", fontsize=8)
    fig2, axs = plt.subplots(3, 1, figsize=(8., 6.4), sharex=True)
    for j, axis in enumerate(axs):
        axis.plot(t, p[:, j], color="#225b9c", lw=1.7, label="Quintic trajectory")
        axis.scatter(traj.knot_times, path[:, j], color="#d36b24", marker="x", s=42,
                     zorder=3, label="Path waypoints")
        axis.set_ylabel("xyz"[j]+" (m)")
        axis.grid(alpha=.22)
    axs[0].legend(loc="best", fontsize=8)
    axs[0].set_title("Waypoint-interpolating C2 trajectory")
    axs[-1].set_xlabel("Time (s)")
    fig2.tight_layout()
    return fig1, fig2


def main(argv=None):
    parser = argparse.ArgumentParser(description="3D A* and safe C2 quintic trajectories")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--obstacles", type=int, default=100)
    parser.add_argument("--resolution", type=float, default=.5)
    parser.add_argument("--start", type=float, nargs=3, default=START, metavar=("X", "Y", "Z"))
    parser.add_argument("--goal", type=float, nargs=3, default=GOAL, metavar=("X", "Y", "Z"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent/"results"/"demo")
    parser.add_argument("--no-show", action="store_true", help="Save two figures without opening windows")
    args = parser.parse_args(argv)
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib
    import matplotlib.pyplot as plt
    try:
        env = FlightEnvironment(args.obstacles, args.seed)
        planner, path, traj, metrics, samples = solve(env, args.start, args.goal, args.resolution)
    except (PlanningError, ValueError, RuntimeError) as exc:
        print(f"Planning failed: {exc}", file=sys.stderr)
        return 2
    metrics["runtime"] = dict(python=platform.python_version(), numpy=np.__version__,
                              matplotlib=matplotlib.__version__, platform=platform.platform())
    save_data(args.output, env, planner, path, traj, metrics, samples)
    figures = plot_results(env, path, traj, samples)
    for fig, name in zip(figures, ["path_3d.png", "trajectory_xyz.png"]):
        fig.savefig(args.output/name, bbox_inches="tight")
    print(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"Results: {args.output.resolve()}")
    if args.no_show:
        plt.close("all")
    else:
        # Both figures exist before the single blocking call.
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
