# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A **code verification** harness for authors of numerical PDE solvers: MMS source-term
generation, grid-refinement sweeps, order-of-accuracy fitting, GCI per ASME V&V 20, and
conservation budgets. `pytest` proves the code runs; vvkit proves the discretisation
converges at the claimed order.

**Validation against experiment is explicitly out of scope** (`PROJECT_SPEC.md` §2), as
are UQ, mesh generation, and solving anything. vvkit is never a solver.

## Commands

```bash
uv sync                                   # environment from pyproject.toml
uv run pytest                             # the suite
uv run pytest tests/test_mms.py::test_mms_symbolic_cancellation   # one test
uv run pytest -k conservation             # by keyword
uv run ruff check src tests
uv run mypy src
uv run python -m vvkit.cli.main --help    # the CLI, without installing the script
```

The console script is `vv`. `python -m vvkit.cli.main` is equivalent and works from a
source checkout.

## Architecture

### The JSON contract is the data model

`StudyResultSummary` in `report/emitters.py` is the artefact. The HTML report is a
rendering of it, the JUnit XML a projection of it, and a regression baseline is a diff
against it (`PROJECT_SPEC.md` §4.6). `schema_version` is not broken without a migration.
Anything that needs to survive a run belongs on that dataclass, not in console output.

### `api.py` does the work, `cli/main.py` decides how to show it

`run_study()` returns a summary and prints nothing unless handed a `rich` Console; a
study that merely *fails* returns `passed=False` rather than raising. Only a study that
cannot be carried out raises (`StudyError`, `SolverFailed`). The CLI adds presentation and
the exit code; the pytest plugin and any other caller use the API directly.

`plan_study()` resolves cases, working directories and report destinations **without
constructing an adapter** — which for the Athena++ plugin means running `configure` and
`make`. That is what `vv dry-run` is; keep it solver-free.

Report paths resolve relative to the **config file**, not the process's working
directory (`resolve_report_dir`).

### Adapters

Duck-typed protocol in `runner/adapters.py`: `run(case, workdir) -> SolverResult`.
Registered through the `vvkit.adapters` entry-point group; readers through
`vvkit.readers`. `CommandAdapter` and `CallableAdapter` cover the generic cases;
`plugins/athena.py` is the one full plugin.

Two **optional** methods enable the run cache: `fingerprint(case)` and
`read_existing(case, workdir)`. An adapter implementing neither never gets a cache hit —
deliberately, since reporting stale numbers as fresh is worse than re-running.

An adapter must hand back what the solver produced, unaveraged and unreordered. Deciding
what a cell average means is vvkit's job; an adapter that interpolates makes the measured
order its own property rather than the solver's.

### The measurement pipeline, and where it is easy to get wrong

Config → cases → adapter → **cell bounds** → cell-averaged exact solution → weighted
norms → least-squares order → GCI.

- **Cell bounds come from the declared domain**, not from the reported coordinate ± h/2
  (`norms/quadrature.py:cell_bounds_from_domain`). A finite-volume code need not report
  the arithmetic midpoint — Athena++ reports the volume centroid, `m + h²/(12m)` in
  cylindrical r — and treating that as a midpoint displaces every cell by O(h²), the same
  order as the error being measured. Consequence: `mms.domain` must match the mesh.
- **Norms are cell-measure weighted**, not per-cell means. On a cylindrical mesh a cell at
  r = 5 has fifty times the volume of one at r = 0.1.
- **`reference: cell_average` is the default for a reason.** Point-sampling the exact
  solution caps the observed order at 2 however good the scheme is.
- **Every mapped field is measured**, each against its own entry when `mms.solution` is a
  dict. Series are labelled `field/norm`, or by the norm alone when there is one field.

### Conservation is a time series

`checks.conservation` reads a column of `SolverResult.history`, not a snapshot: a falling
total cannot be told from a flux without the fluxes. `flux_in`/`flux_out` are **rates**,
integrated against the time column, and `flux_scale` reconciles units — a solver commonly
reports a total in one system and a rate in another. The check also reports when its own
verdict is limited by how often the solver wrote history rather than by the solver.

## Traps this repository has already been bitten by

- **Line endings.** Developed on Windows, solver runs under WSL, and both gits see the
  same tree. `.gitattributes` pins this; without it `git status` from the wrong side
  showed 79 modified files where two had changed, and committing would have rewritten
  every line ending in one unreviewable commit.
- **`athena_source` rebuilds the tree you point it at** (`configure.py && make clean &&
  make`) and leaves `bin/athena` holding the last problem configured. Point it at a
  scratch checkout — `git worktree add` — never at a tree you also work in by hand.
- **Config validation is strict** (`extra="forbid"` on every model, with a did-you-mean
  suggestion). Adding a config key means adding it to the model; a scaffold or example
  with a stale key now fails loudly, and `tests/test_cli_report.py` validates every
  shipped example.
- **`vv mms` emits a signature from the operator's own variables.** Anything that hardcodes
  `(x, t)` breaks every problem with more than one spatial dimension.

## Conventions

From `PROJECT_SPEC.md` §7, and they are load-bearing:

- **Never report a result the mathematics does not support.** A failed asymptotic-range
  test is "unreliable", not a green number. A two-point least-squares fit is refused
  rather than reported with R² = 1.0 and zero standard error. A GCI built from
  cancellation is reported as unavailable.
- **A diagnostic must name the right cause.** An error series that plateaus is not a
  round-off floor; saying so sends the reader after the wrong thing.
- **No network access at runtime.** Air-gapped environments are a target.
- **Errors are diagnoses, not tracebacks**, and a failure in one part of a study must not
  discard the parts that succeeded — solver time is the expensive thing here.

Commit messages: what changed and why the previous behaviour was wrong, in prose.

## Where to read what

| you are about to | read |
|---|---|
| change the mathematics | `PROJECT_SPEC.md` §3 — the normative statements, with citations |
| change the config schema | `config.py` — the models *are* the schema |
| change what a report contains | `report/emitters.py` — the contract, then its renderings |
| write an adapter | `runner/adapters.py`, then `plugins/athena.py` as the worked case |
| change the CLI | `api.py` first; `cli/main.py` should stay presentation |

`wiki/` is a git submodule holding the user-facing documentation. `docs/STATE.md` is a
milestone log and has drifted from the tree before — trust the code over it.
