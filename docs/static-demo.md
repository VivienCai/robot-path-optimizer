# Static integration demo

Follow the [README setup](../README.md#run-locally) first to activate the virtual
environment and install NumPy and Matplotlib. From the repository root, run:

```sh
python main.py
python main.py --method both --max-iterations 10
```

The first command runs steepest descent. The second runs both steepest descent
and modified Newton on the same scenario with the same shared settings, penalty
schedule, and independent validation.

The default is a short integration check with at most 10 accepted updates per
penalty stage. It is not a final experiment. Increase `--max-iterations` for
longer runs, and inspect every stage's termination reason and the final
feasibility result before drawing conclusions.

Outputs:

- `results/static_demo/comparison.json`: paths, settings, weights, stage
  histories, validation, solver work, runtime, and termination reasons.
- `figures/static_demo/`: initial versus final paths and a separate objective
  history for each fixed penalty weight. A feasible fallback, when available,
  is saved as a separate labelled plot and does not replace an infeasible
  final iterate.

Use `--output-dir` and `--figure-dir` to preserve different runs in separate
directories. Each run replaces `comparison.json` and clears the demo's reserved
PNG filenames from the selected figure directory before saving current plots.
This removes old method, fallback, and penalty-stage plots while preserving
unrelated files and subdirectories. Reserved names start with `steepest_descent_`
or `modified_newton_` and end in `final_path.png`, `feasible_fallback.png`, or
`stage_<positive integer>_history.png`.
`--no-plots` skips figure creation and clears any old demo plots in the selected
directory without creating it if absent. Plotting runs after the solvers and is
excluded from reported solver runtime. Regenerating plots from saved JSON below
uses the same cleanup rule.

If the JSON was saved but plotting failed (for example, because Matplotlib
was missing), install the dependencies and regenerate the figures without
running the solvers again:

```sh
python -c 'import json; from pathlib import Path; from robot_path_optimizer.static_demo import save_figures; report = Path("results/static_demo/comparison.json"); save_figures(json.loads(report.read_text()), Path("figures/static_demo"))'
```

Unavailable methods and errors remain in the JSON, and the command exits with
status 1 if any selected method is unavailable, errors, or has an incomplete
schedule. Exit status 0 means results were evaluated; check feasibility and
termination reasons separately. In particular, completing the penalty schedule
does not mean convergence or feasibility.
