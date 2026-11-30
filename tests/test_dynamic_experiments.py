import json
import unittest

import numpy as np

from robot_path_optimizer.experiments.dynamic import (
    compare_dynamic, crossing_scenario, simulate, validate_motion,
)
from robot_path_optimizer.optimizers.steepest_descent import optimize
from robot_path_optimizer.planning.scenarios import static_scenario


class DynamicExperimentTests(unittest.TestCase):
    def test_detects_collision_between_clear_clock_ticks(self):
        scenario = crossing_scenario()
        report = validate_motion(scenario, [3, 5], [7, 5], 2, 6, 2)
        self.assertFalse(report["feasible"])
        self.assertAlmostEqual(report["minimum_clearance"], -1.2)
        self.assertAlmostEqual(report["max_constraint_violation"], 1.3)

    def test_checks_speed_even_without_obstacles(self):
        scenario = static_scenario()
        scenario["obstacles"] = []
        report = validate_motion(scenario, [1, 5], [4, 5], 0, 1, 2)
        self.assertFalse(report["feasible"])
        self.assertEqual(report["max_constraint_violation"], 1.0)

    def test_colliding_initial_pose_at_goal_is_a_failure(self):
        scenario = static_scenario()
        scenario.update(start=[5, 5], goal=[5, 5])
        result = simulate(scenario, None, {}, [10])
        self.assertFalse(result["goal_reached_without_collision"])
        self.assertEqual(result["termination_reason"], "Initial pose failed validation.")
        self.assertAlmostEqual(result["minimum_clearance"], -1.2)
        self.assertEqual(result["updates"], [])

    def test_rejects_nonfinite_collision_projection(self):
        scenario = static_scenario()
        scenario["obstacles"][0]["position_at"] = lambda t: [1e200 * (1 + t), 5]
        with self.assertRaisesRegex(FloatingPointError, "Collision projection"):
            validate_motion(scenario, [1, 5], [2, 5], 0, 1, 2)

    def test_waits_in_place_when_plan_is_unsafe_but_wait_is_clear(self):
        scenario = static_scenario()
        result = simulate(scenario, optimize, {"max_iterations": 0}, [10], steps=2)
        self.assertEqual([update["action"] for update in result["updates"]], ["wait", "wait"])
        self.assertEqual(result["route"], [[1, 5], [1, 5], [1, 5]])
        self.assertEqual(result["distance_travelled"], 0)
        self.assertFalse(result["goal_reached_without_collision"])

    def test_stops_when_neither_plan_nor_wait_is_safe(self):
        scenario = static_scenario()
        scenario["obstacles"][0]["position_at"] = lambda t: [1, 2 + 6 * t]
        result = simulate(scenario, optimize, {"max_iterations": 0}, [10], steps=1)
        self.assertEqual(result["updates"][0]["action"], "stop")
        self.assertGreater(result["updates"][0]["waiting_violation"], 0)
        self.assertEqual(result["route"], [[1, 5]])
        self.assertFalse(result["goal_reached_without_collision"])

    def test_crossing_experiment_replans_and_validates_every_executed_interval(self):
        scenario = crossing_scenario()
        result = simulate(scenario, optimize, {"max_iterations": 10}, [10, 100, 1000])
        self.assertTrue(result["goal_reached_without_collision"])
        self.assertGreater(len(result["updates"]), 1)
        self.assertGreater(result["function_evaluations"], 0)
        for tick, (start, end) in enumerate(zip(result["route"][:-1], result["route"][1:])):
            self.assertTrue(validate_motion(scenario, start, end, tick, tick + 1, 1.5)["feasible"])
        np.testing.assert_allclose(result["route"][-1], scenario["goal"])
        json.dumps(result, allow_nan=False)

    def test_comparison_retains_unavailable_method_in_both_cases(self):
        rows = list(compare_dynamic({"pending": None}, {}))
        self.assertEqual([row["case"] for row in rows], ["stationary_control", "crossing_obstacle"])
        self.assertTrue(all(row["status"] == "unavailable" for row in rows))
