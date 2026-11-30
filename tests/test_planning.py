"""Geometric regressions and behavioural acceptance checks (standard unittest)."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flight_environment import FlightEnvironment
from path_planner import AStarPlanner, InvalidEndpointError, PlanningError, path_length
from trajectory_generator import TrajectoryGenerator


class PlanningTests(unittest.TestCase):
    def empty(self, size=(4., 4., 3.)):
        return FlightEnvironment(0, cylinders=[], space_size=size)

    def test_empty_diagonal_optimum(self):
        planner = AStarPlanner(self.empty(), (0, 0, 0), (3, 3, 3), 1.)
        path = planner.plan()
        self.assertAlmostEqual(path_length(path), 3*np.sqrt(3))
        self.assertAlmostEqual(path_length(planner.raw_path), path_length(path))
        self.assertEqual(len(path), 2)

    def test_segment_middle_collision(self):
        env = FlightEnvironment(cylinders=[[2, 2, 3, .12]], space_size=(4, 4, 3))
        self.assertFalse(env.is_collide((1, 2, 1)))
        self.assertFalse(env.is_collide((3, 2, 1)))
        self.assertFalse(env.segment_is_safe((1, 2, 1), (3, 2, 1)))

    def test_tangent_and_vertical_caps(self):
        env = FlightEnvironment(cylinders=[[2, 2, 1, .3]], space_size=(4, 4, 3))
        self.assertFalse(env.segment_is_safe((1, 2.5, .5), (3, 2.5, .5)))
        self.assertTrue(env.segment_is_safe((1, 2, 2), (3, 2, 2)))
        self.assertFalse(env.segment_is_safe((2, 2, 0), (2, 2, 2)))
        self.assertTrue(env.segment_is_safe((2, 2, 1.1), (2, 2, 2)))

    def test_no_corner_cutting_and_shortening(self):
        env = FlightEnvironment(cylinders=[[2, 2, 3, .35]], space_size=(4, 4, 3))
        planner = AStarPlanner(env, (.5, .5, 0), (3.5, 3.5, 2), .5)
        path = planner.plan()
        for route in (path, planner.raw_path):
            self.assertTrue(all(env.segment_is_safe(a, b) for a, b in zip(route[:-1], route[1:])))
        self.assertLessEqual(path_length(path), path_length(planner.raw_path)+1e-10)
        np.testing.assert_array_equal(path[0], [.5, .5, 0])
        np.testing.assert_array_equal(path[-1], [3.5, 3.5, 2])

    def test_arbitrary_endpoints(self):
        path = AStarPlanner(self.empty(), (.13, .27, .31), (3.71, 3.62, 2.29)).plan()
        np.testing.assert_allclose(path[[0, -1]], [[.13, .27, .31], [3.71, 3.62, 2.29]])

    def test_boundary_and_invalid_endpoints(self):
        env = self.empty()
        self.assertFalse(env.is_outside((0, 4, 3)))
        self.assertTrue(env.is_outside((-1e-8, 0, 0)))
        for point in [(-1, 0, 0), (np.nan, 0, 0)]:
            with self.assertRaises(InvalidEndpointError):
                AStarPlanner(env, point, (3, 3, 2)).plan()
        env = FlightEnvironment(cylinders=[[1, 1, 3, .3]], space_size=(4, 4, 3))
        with self.assertRaises(InvalidEndpointError):
            AStarPlanner(env, (1, 1, 0), (3, 3, 2)).plan()

    def test_no_solution(self):
        # A full-height inflated cylinder blocks the entire y-width.
        env = FlightEnvironment(cylinders=[[2, .5, 1, .51]], space_size=(4, 1, 1))
        with self.assertRaises(PlanningError):
            AStarPlanner(env, (0, .5, .5), (4, .5, .5), .5).plan()

    def test_identical_endpoints_and_duplicate_waypoints(self):
        env = self.empty()
        path = AStarPlanner(env, (1, 1, 1), (1, 1, 1)).plan()
        traj = TrajectoryGenerator(env).generate(path)
        t, p, v, a = traj.sample()
        self.assertEqual(len(t), 1)
        np.testing.assert_allclose(p, [[1, 1, 1]])
        np.testing.assert_allclose(v+a, 0)
        traj = TrajectoryGenerator(env).generate([[1, 1, 1], [1, 1, 1], [2, 2, 2]])
        self.assertEqual(len(traj.waypoints), 2)

    def test_interpolation_and_c2_joins(self):
        env = self.empty()
        path = np.array([[0, 0, 0], [1, .5, .8], [2, 2, 1], [4, 3, 2]])
        traj = TrajectoryGenerator(env).generate(path)
        np.testing.assert_allclose(traj.evaluate(traj.knot_times), path, atol=1e-6)
        self.assertLess(max(traj.join_errors()), 1e-9)
        np.testing.assert_allclose(traj.evaluate([0, traj.knot_times[-1]], 1), 0, atol=1e-10)
        np.testing.assert_allclose(traj.evaluate([0, traj.knot_times[-1]], 2), 0, atol=1e-10)
        self.assertTrue(traj.stats["safety_certified"])

    def test_continuous_certificate_rejects_hump(self):
        env = self.empty()
        q = np.array([[0, 1, 1], [1, 1, 1], [2, 1, 5],
                      [2, 1, 5], [3, 1, 1], [4, 1, 1]], float)
        self.assertFalse(env.bezier_is_safe(q))
        env = FlightEnvironment(cylinders=[[2, 2, 3, .1]], space_size=(4, 4, 3))
        q = np.array([[0, 2, 1]]*3+[[4, 2, 1]]*3, float)
        self.assertFalse(env.bezier_is_safe(q))

    def test_safe_scaling_near_boundary(self):
        env = self.empty()
        # An unconstrained tangent overshoots x=0 after the middle point.
        path = np.array([[1., 0., 1.], [0., 1., 1.], [0., 2., 1.]])
        traj = TrajectoryGenerator(env).generate(path)
        self.assertEqual(traj.velocity_scale, 0.)
        self.assertTrue(traj.stats["fallback_stop_at_knots"])
        self.assertTrue(all(env.bezier_is_safe(b) for b in traj.controls))

    def test_no_solution_does_not_silently_resample(self):
        a, b = FlightEnvironment(10, seed=5), FlightEnvironment(10, seed=5)
        np.testing.assert_array_equal(a.cylinders, b.cylinders)

    def test_invalid_parameters_and_unsafe_path(self):
        with self.assertRaises(ValueError):
            AStarPlanner(self.empty(), (0, 0, 0), (1, 1, 1), resolution=0)
        with self.assertRaises(ValueError):
            TrajectoryGenerator(self.empty(), nominal_speed=0)
        env = FlightEnvironment(cylinders=[[2, 2, 3, .1]], space_size=(4, 4, 3))
        with self.assertRaises(ValueError):
            TrajectoryGenerator(env).generate([[0, 2, 1], [4, 2, 1]])

    def test_default_entry_creates_two_figures_before_show(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import main
        seen = []
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(plt, "show", side_effect=lambda: seen.append(len(plt.get_fignums()))):
                with patch("builtins.print"):
                    result = main.main(["--output", folder])
            self.assertEqual(result, 0)
            self.assertEqual(seen, [2])
            for filename in ["path_3d.png", "trajectory_xyz.png", "metrics.json"]:
                self.assertTrue((Path(folder)/filename).exists())
        plt.close("all")


if __name__ == "__main__":
    unittest.main()
