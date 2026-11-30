import json
import unittest

import numpy as np

from robot_path_optimizer.experiments.dynamic import (
    SLALOM_SIMULATION, compare_dynamic, crossing_scenario, simulate, validate_motion,
)
from robot_path_optimizer.optimizers.steepest_descent import optimize
from robot_path_optimizer.planning.scenarios import (
    detour_demo_scenario, multi_obstacle_scenario, slalom_scenario, static_scenario,
)


class DynamicExperimentTests(unittest.TestCase):
    def test_slalom_blocks_both_passages_and_preserves_crossing_geometry(self):
        fixed = slalom_scenario("fixed")
        staggered = slalom_scenario("staggered")
        delayed = slalom_scenario("delayed")
        for control, moving in zip(fixed["obstacles"][:2], staggered["obstacles"][:2]):
            np.testing.assert_allclose(control["position_at"](0), moving["position_at"](20))
        for parked, moving, time in zip(fixed["obstacles"][2:], staggered["obstacles"][2:], (4, 12)):
            self.assertEqual(parked["radius"], moving["radius"])
            np.testing.assert_allclose(parked["position_at"](0), moving["position_at"](time))
            np.testing.assert_array_equal(parked["position_at"](20), parked["position_at"](0))
        for moving, shifted in zip(staggered["obstacles"][2:], delayed["obstacles"][2:]):
            self.assertEqual(moving["radius"], shifted["radius"])
            for time in (2, 10, 20):
                np.testing.assert_allclose(shifted["position_at"](time), moving["position_at"](time - 2))

        seed = np.linspace(fixed["start"], fixed["goal"], 11)
        for tick in (3, 7):
            with self.subTest(tick=tick):
                start, end = seed[tick:tick + 2]
                motion = (start, end, tick * 2, (tick + 1) * 2, SLALOM_SIMULATION["max_speed"])
                self.assertFalse(validate_motion(fixed, *motion)["feasible"])
                self.assertFalse(validate_motion(staggered, *motion)["feasible"])

    def test_planning_buffer_does_not_tighten_execution_speed_limit(self):
        scenario = static_scenario()
        scenario.update(goal=[2.49, 5.0], obstacles=[])
        objective_values = []

        def inspect_objective(objective, x0, settings):
            objective_values.append(objective(x0))
            return optimize(objective, x0, settings)

        result = simulate(
            scenario, inspect_objective, {"max_iterations": 0}, [100],
            steps=1, planning_buffer=0.03,
        )
        self.assertAlmostEqual(objective_values[0], 1.49 + 100 * 0.02**2)
        self.assertTrue(result["goal_reached_without_collision"])
        self.assertEqual(result["max_constraint_violation"], 0.0)

    def test_detour_demo_blocks_every_direct_crossing_time(self):
        scenario = detour_demo_scenario()
        obstacle = scenario["obstacles"][0]
        x = obstacle["position_at"](0)[0]
        earliest = (x - scenario["start"][0]) / 1.5
        latest = 10.0 - (scenario["goal"][0] - x) / 1.5
        required = obstacle["radius"] + scenario["robot_radius"] + scenario["safety_margin"]

        # For affine motion, the maximum deviation over this window is at an endpoint.
        for time in (earliest, latest):
            distance = abs(obstacle["position_at"](time)[1] - scenario["start"][1])
            self.assertLess(distance, required)

    def test_multi_obstacle_cases_control_motion_and_timing(self):
        parked = multi_obstacle_scenario("parked")
        early = multi_obstacle_scenario("early")
        staggered = multi_obstacle_scenario("staggered")

        for scenario in (parked, early, staggered):
            self.assertEqual(len(scenario["obstacles"]), 3)
        for control, advanced, standard in zip(
            parked["obstacles"], early["obstacles"], staggered["obstacles"],
        ):
            self.assertEqual(control["radius"], standard["radius"])
            self.assertEqual(advanced["radius"], standard["radius"])
            np.testing.assert_allclose(control["position_at"](10), standard["position_at"](0))
            for time in (0, 5, 10):
                np.testing.assert_allclose(
                    advanced["position_at"](time), standard["position_at"](time + 2)
                )

        np.testing.assert_allclose(staggered["obstacles"][1]["position_at"](3), [3.2, 5.0])
        np.testing.assert_allclose(staggered["obstacles"][2]["position_at"](7), [7.0, 5.0])

    def test_staggered_crossings_block_the_timed_straight_seed(self):
        case = multi_obstacle_scenario("staggered")
        control = multi_obstacle_scenario("parked")
        for tick in (2, 7):
            with self.subTest(tick=tick):
                start = [1.0 + 0.8 * tick, 5.0]
                end = [start[0] + 0.8, 5.0]
                self.assertFalse(validate_motion(case, start, end, tick, tick + 1, 1.5)["feasible"])
                self.assertTrue(validate_motion(control, start, end, tick, tick + 1, 1.5)["feasible"])

    def test_staggered_case_has_feasible_detour_before_deadline(self):
        scenario = multi_obstacle_scenario("staggered")
        # Pass below both crossings. This route is a feasibility reference.
        route = [
            scenario["start"], (1.7, 3.95), (2.95, 3.2), (4.3, 3.3), (5.5, 3.5),
            (6.4, 3.7), (7.25, 3.65), (8.2, 3.7), (8.7, 4.5), scenario["goal"],
        ]
        self.assertLessEqual(len(route) - 1, 10)
        for tick, (start, end) in enumerate(zip(route[:-1], route[1:])):
            with self.subTest(tick=tick):
                self.assertTrue(validate_motion(scenario, start, end, tick, tick + 1, 1.5)["feasible"])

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

    def test_comparison_uses_the_supplied_scenario_for_each_method(self):
        scenarios = [multi_obstacle_scenario("parked")]
        methods = {"steepest_descent": optimize, "pending": None}
        rows = list(compare_dynamic(methods, {"max_iterations": 0}, scenarios=scenarios))
        self.assertEqual([row["case"] for row in rows], ["multi_obstacle_parked"] * 2)
        self.assertTrue(rows[0]["goal_reached_without_collision"])
        self.assertEqual(rows[1]["status"], "unavailable")
