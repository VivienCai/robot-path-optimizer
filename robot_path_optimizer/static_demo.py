"""Run the static integration demo and save real solver results and plots.

Usage: python main.py --method both --max-iterations 10
Uses the shared static experiment runner for both optimizers. The default
budget is a smoke run, not a final experiment or a guarantee of convergence or
feasibility.
"""

import argparse
import json
import re
from pathlib import Path

from .experiments.static import SHARED_SETTINGS, compare_static, load_methods, static_cases
from .planning.scenarios import static_scenario


def clear_demo_figures(directory):
    """Remove only filenames reserved for this demo, without creating a folder."""
    if not directory.exists():
        return
    pattern = re.compile(
        r"(?:steepest_descent|modified_newton)_"
        r"(?:final_path|feasible_fallback|stage_[1-9][0-9]*_history)\.png"
    )
    for path in directory.iterdir():
        if pattern.fullmatch(path.name) and path.is_file():
            path.unlink()


def save_figures(rows, directory):
    """Keep the final iterate, feasible fallback, and penalty stages distinct."""
    clear_demo_figures(directory)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .visualization import plot_objective_history, plot_path

    directory.mkdir(parents=True, exist_ok=True)
    scenario = static_scenario()
    for row in rows:
        if "path" not in row:
            continue
        method = row["method"]
        feasible = row["goal_reached_without_collision"]
        fig, _ = plot_path(
            scenario, row["path"], initial_path=row["initial_path"],
            title=f"{method}: final iterate (feasible={feasible})",
        )
        fig.savefig(directory / f"{method}_final_path.png", dpi=150)
        plt.close(fig)
        fallback = row["feasible_fallback"]
        if fallback is not None:
            fig, _ = plot_path(
                scenario, fallback["path"], initial_path=row["initial_path"],
                title=f"{method}: feasible fallback from {fallback['source']}",
            )
            fig.savefig(directory / f"{method}_feasible_fallback.png", dpi=150)
            plt.close(fig)
        for index, stage in enumerate(row["stages"], start=1):
            if not stage["objective_history"]:
                continue
            fig, _ = plot_objective_history(
                stage["objective_history"],
                title=f"{method}: stage {index}, rho={stage['rho']:g}",
            )
            fig.savefig(directory / f"{method}_stage_{index}_history.png", dpi=150)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", choices=("steepest_descent", "modified_newton", "both"),
        default="steepest_descent",
    )
    parser.add_argument("--max-iterations", type=int, default=10,
                        help="accepted updates per penalty stage (default: 10, smoke run)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/static_demo"))
    parser.add_argument("--figure-dir", type=Path, default=Path("figures/static_demo"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.max_iterations < 0:
        parser.error("--max-iterations must be nonnegative")

    methods = load_methods()
    if args.method != "both":
        methods = {args.method: methods[args.method]}
    settings = {**SHARED_SETTINGS, "max_iterations": args.max_iterations}
    rows = list(compare_static(static_cases(), methods, settings))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_file = args.output_dir / "comparison.json"
    result_file.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print(f"Saved results: {result_file}")
    for row in rows:
        print(f"\n{row['method']}: {row['status']}")
        if "path" in row:
            print(f"  Final path length: {row['path_length']:.8g}")
            print(f"  Feasible: {row['goal_reached_without_collision']} "
                  f"(tolerance={row['feasibility_tolerance']:g})")
            print(f"  Minimum clearance: {row['minimum_clearance']}")
            print(f"  Maximum constraint violation: {row['max_constraint_violation']:.8g}")
            print(f"  Accepted updates: {row['iterations']}; "
                  f"objective evaluations: {row['function_evaluations']}; "
                  f"solver runtime: {row['runtime']:.3f}s")
        print(f"  Termination: {row['termination_reason']}")
    if args.no_plots:
        clear_demo_figures(args.figure_dir)
    else:
        save_figures(rows, args.figure_dir)
        print(f"\nSaved figures: {args.figure_dir}")
    return int(any(row["status"] != "evaluated" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
