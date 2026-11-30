"""Reproduce all 30 density cases and 3 resolution cases; no GUI or plot timing."""
from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from flight_environment import FlightEnvironment
from main import DEFAULT_SEED, solve
from path_planner import InvalidEndpointError, PlanningError


def run_case(count, seed, resolution):
    started = perf_counter()
    try:
        env = FlightEnvironment(count, seed)
        _, _, _, metrics, _ = solve(env, resolution=resolution)
        return metrics
    except (InvalidEndpointError, PlanningError, ValueError, RuntimeError) as exc:
        status = ("invalid_endpoint" if isinstance(exc, InvalidEndpointError)
                  else "no_grid_path" if isinstance(exc, PlanningError) else "error")
        return dict(obstacle_count=count, seed=seed, resolution_m=resolution,
                    status=status, error=str(exc), elapsed_seconds=perf_counter()-started)


def write_csv(path, records):
    fields = list(dict.fromkeys(k for row in records for k in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def summarize(records):
    summaries = []
    for count in (50, 100, 150):
        group = [r for r in records if r["obstacle_count"] == count]
        ok = [r for r in group if r["status"] == "success"]
        invalid = sum(r["status"] == "invalid_endpoint" for r in group)
        row = dict(obstacle_count=count, total=len(group), invalid_endpoints=invalid,
                   successful=len(ok), valid_cases=len(group)-invalid,
                   all_case_success_rate=len(ok)/len(group),
                   valid_case_success_rate=len(ok)/(len(group)-invalid) if len(group) > invalid else None)
        for key in ("raw_length_m", "path_length_m", "search_seconds", "shortening_seconds",
                    "planning_seconds", "trajectory_seconds", "expanded_nodes", "path_points",
                    "sampled_min_obstacle_clearance_m", "velocity_scale"):
            vals = [r[key] for r in ok]
            row[key+"_mean"] = float(np.mean(vals)) if vals else None
            row[key+"_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        row["length_reduction_percent_mean"] = float(np.mean([
            100*(1-r["path_length_m"]/r["raw_length_m"]) for r in ok])) if ok else None
        row["max_waypoint_error_m"] = max((r["waypoint_error_m"] for r in ok), default=None)
        summaries.append(row)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent/"results"/"benchmark")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for count in (50, 100, 150):
        for seed in range(10):
            row = run_case(count, seed, .5)
            records.append(row)
            print(f"N={count:3d} seed={seed}: {row['status']} "
                  f"{row.get('planning_seconds', 0.):.3f}s", flush=True)
            # Checkpoint includes failures if the run is interrupted.
            (args.output/"density_cases.json").write_text(json.dumps(records, ensure_ascii=False,
                                                                       indent=2)+"\n", encoding="utf-8")
    resolutions = [run_case(100, DEFAULT_SEED, r) for r in (.25, .5, 1.)]
    summary = summarize(records)
    for filename, data in [("density_summary.json", summary), ("resolution_cases.json", resolutions)]:
        (args.output/filename).write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    write_csv(args.output/"density_cases.csv", records)
    write_csv(args.output/"density_summary.csv", summary)
    write_csv(args.output/"resolution_cases.csv", resolutions)
    metadata = dict(python=platform.python_version(), numpy=np.__version__,
                    platform=platform.platform(), processor=platform.processor(),
                    timing="perf_counter, one run per map, excludes plotting and map generation; includes grid preparation",
                    density_seeds=list(range(10)), densities=[50, 100, 150],
                    resolution_seed=DEFAULT_SEED, margin_m=.2,
                    invalid_policy="Retain and count invalid endpoints separately; never resample.")
    (args.output/"runtime.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
