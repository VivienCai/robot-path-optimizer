# Static integration demo

Run from the repository root after installing `requirements.txt`:

```sh
python main.py
python main.py --method both --max-iterations 10
```

The first command runs steepest descent. The second runs both solvers once
`modified_newton.py` from PR #10 is available. This entry point depends on the
static experiment runner from PR #7; it reuses that runner's scenario, shared
settings, penalty schedule, and independent validation.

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
directories; repeated runs with the same directories overwrite matching files.
`--no-plots` skips figure creation. Plotting runs after the solvers and is
excluded from reported solver runtime.

Unavailable methods and errors remain in the JSON, and the command exits with
status 1 if any selected method is unavailable, errors, or has an incomplete
schedule. Exit status 0 means results were evaluated; check feasibility and
termination reasons separately. In particular, completing the penalty schedule
does not mean convergence or feasibility.
