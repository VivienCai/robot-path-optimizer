"""CLI regressions using zero solver updates and isolated output directories."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from robot_path_optimizer.experiments.static import DEFAULT_WEIGHTS


class StaticDemoCliTests(unittest.TestCase):
    def run_demo(self, root, *options):
        completed = subprocess.run(
            [sys.executable, "main.py", "--max-iterations", "0",
             "--output-dir", str(root / "results"),
             "--figure-dir", str(root / "figures"), *options],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        return json.loads((root / "results" / "comparison.json").read_text())

    def assert_report(self, rows, methods):
        self.assertEqual([row["method"] for row in rows], methods)
        for row in rows:
            self.assertEqual(row["status"], "evaluated")
            self.assertEqual(row["settings"]["max_iterations"], 0)
            self.assertEqual([stage["rho"] for stage in row["stages"]], list(DEFAULT_WEIGHTS))
            for stage in row["stages"]:
                self.assertEqual(stage["iterations"], 0)
                self.assertEqual(len(stage["objective_history"]), 1)

    def test_selected_methods_and_stages_without_creating_figures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for method, expected in (
                ("steepest_descent", ["steepest_descent"]),
                ("modified_newton", ["modified_newton"]),
                ("both", ["steepest_descent", "modified_newton"]),
            ):
                with self.subTest(method=method):
                    rows = self.run_demo(root, "--method", method, "--no-plots")
                    self.assert_report(rows, expected)
                    self.assertFalse((root / "figures").exists())

    def test_reruns_remove_old_demo_figures_and_preserve_unrelated_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            figures = root / "figures"
            rows = self.run_demo(root, "--method", "both")
            self.assert_report(rows, ["steepest_descent", "modified_newton"])
            self.assertEqual(len(list(figures.glob("*.png"))), 8)
            # Represent optional output left behind by an earlier report.
            (figures / "steepest_descent_feasible_fallback.png").write_bytes(b"old fallback")
            (figures / "modified_newton_stage_12_history.png").write_bytes(b"old stage")
            unrelated = {
                "notes.txt": b"keep notes",
                "unrelated.png": b"keep image",
                "modified_newton_stage_notes_history.png": b"keep similar name",
            }
            for name, content in unrelated.items():
                (figures / name).write_bytes(content)

            rows = self.run_demo(root)  # Default method is steepest descent only.
            self.assert_report(rows, ["steepest_descent"])
            expected = {"steepest_descent_final_path.png"}
            expected.update(f"steepest_descent_stage_{i}_history.png" for i in (1, 2, 3))
            self.assertEqual({p.name for p in figures.iterdir()}, expected | unrelated.keys())
            for name in expected:
                self.assertTrue((figures / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            # A no-plots rerun must not leave the previous report's demo images.
            rows = self.run_demo(root, "--no-plots")
            self.assert_report(rows, ["steepest_descent"])
            self.assertEqual({p.name for p in figures.iterdir()}, set(unrelated))
            for name, content in unrelated.items():
                self.assertEqual((figures / name).read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
