"""Tests for optimizer path utilities and boundary constraints."""

import unittest

import numpy as np

from geometry import validate_path
from objective import (
    boundary_violations,
    pack_path,
    path_length,
    reconstruct_path,
    validate_fixed_endpoints,
)
from scenarios import initial_path, static_scenario


class PathUtilitiesTests(unittest.TestCase):
    def test_pack_and_reconstruct_static_path(self):
        scenario = static_scenario()
        path = initial_path(scenario)
        x = pack_path(path)
        self.assertEqual(x.shape, (40,))
        np.testing.assert_array_equal(x[:4], [*path[1], *path[2]])
        restored = reconstruct_path(scenario, x)
        np.testing.assert_allclose(restored, path)
        first_waypoint = path[1, 0]
        x[0] += 1.0
        self.assertEqual(path[1, 0], first_waypoint)
        self.assertEqual(restored[1, 0], first_waypoint)

    def test_direct_path_from_empty_vector(self):
        scenario = static_scenario()
        path = reconstruct_path(scenario, [])
        np.testing.assert_array_equal(path, [scenario["start"], scenario["goal"]])
        self.assertEqual(pack_path(path).shape, (0,))
        self.assertEqual(path_length(path), 8.0)

    def test_length_sums_diagonal_and_axis_aligned_segments(self):
        path = [[0, 0], [3, 4], [3, 4], [3, 7]]
        self.assertEqual(path_length(path), 8.0)

    def test_invalid_path_data(self):
        for path in ([[0, 0]], [[0, 0, 0], [1, 1, 1]], [[0, 0], [np.nan, 1]]):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    pack_path(path)
                with self.assertRaises(ValueError):
                    path_length(path)

    def test_invalid_optimizer_vectors(self):
        for vector in ([1, 2, 3], [[1, 2]], [1, np.inf]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                reconstruct_path(static_scenario(), vector)


class BoundaryConstraintTests(unittest.TestCase):
    def setUp(self):
        self.scenario = static_scenario()
        self.scenario.update(width=10.0, height=8.0, robot_radius=0.75, safety_margin=0.25)

    def test_signed_residuals_for_all_four_sides(self):
        violations = boundary_violations(self.scenario, [[0, 8], [10, 0], [1, 7], [5, 4]])
        np.testing.assert_array_equal(
            violations,
            [[1, -9, -7, 1], [-9, 1, 1, -7], [0, -8, -6, 0], [-4, -4, -3, -3]],
        )

    def test_empty_waypoints_have_no_constraints(self):
        self.assertEqual(boundary_violations(self.scenario, np.empty((0, 2))).shape, (0, 4))

    def test_boundary_residuals_agree_with_independent_geometry(self):
        path = reconstruct_path(self.scenario, [9.5, 7.75])
        residuals = boundary_violations(self.scenario, path[1:-1])
        report = validate_path(self.scenario, path)
        self.assertAlmostEqual(residuals.max(), report["max_boundary_violation"])

    def test_accepts_endpoints_on_inset_boundaries(self):
        self.scenario.update(start=[1, 1], goal=[9, 7])
        validate_fixed_endpoints(self.scenario)

    def test_accepts_decimal_boundary_with_default_scenario_margin(self):
        scenario = static_scenario()
        scenario["start"] = [0.3, 5.0]
        path = reconstruct_path(scenario, [5.0, 7.0])
        self.assertTrue(validate_path(scenario, path)["feasible"])
        validate_fixed_endpoints(scenario)

    def test_errors_identify_invalid_fixed_endpoint(self):
        for key in ("start", "goal"):
            with self.subTest(endpoint=key), self.assertRaisesRegex(ValueError, key):
                validate_fixed_endpoints({**self.scenario, key: [0.5, 1]})

    def test_rejects_nonfinite_endpoint(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_fixed_endpoints({**self.scenario, "goal": [np.inf, 5]})

    def test_rejects_map_that_cannot_fit_robot(self):
        with self.assertRaisesRegex(ValueError, "too small"):
            validate_fixed_endpoints({**self.scenario, "height": 1.5})


if __name__ == "__main__":
    unittest.main()
