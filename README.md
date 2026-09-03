<p align="center">
  <img src="design/assets/banner.svg" alt="vvkit banner" width="100%">
</p>

# vvkit — Verification & Validation Harness for Numerical Solvers

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type Checking: mypy strict](https://img.shields.io/badge/mypy-strict-brightgreen.svg)](https://mypy.readthedocs.io/)
[![Wiki](https://img.shields.io/badge/docs-wiki-brightgreen.svg)](https://github.com/etrevol/vvkit/wiki)

`vvkit` is the verification framework for computational scientists and numerical solver authors (CFD, thermal-hydraulics, FEM, custom PDE codes). It automates formal code verification through the **Method of Manufactured Solutions (MMS)** ([Roache, 2002](https://doi.org/10.1115/1.1436090)), systematic grid refinement sweeps, **[Grid Convergence Index (GCI)](https://www.asme.org/codes-standards/find-codes-standards/standard-for-verification-and-validation-in-computational-fluid-dynamics-and-heat-transfer)** estimation per [ASME V&V 20-2009](https://www.asme.org/codes-standards/find-codes-standards/standard-for-verification-and-validation-in-computational-fluid-dynamics-and-heat-transfer), discrete conservation budget checks, and regression baseline drift detection.

## Documentation

For detailed installation instructions, architectural overview, mathematical theory, and plugins, please visit the **[vvkit Wiki](https://github.com/etrevol/vvkit/wiki)**.

- **[Setup Guide](https://github.com/etrevol/vvkit/wiki/Getting-Started)**: How to install and configure `vvkit`.
- **[Theory & Mathematical model](https://github.com/etrevol/vvkit/wiki/Theory-&-Mathematical-model)**: Deep dive into the verification mathematics ($L_1$, $L_2$, $L_\infty$ norms, Grid Convergence Index).
- **[Verification Suite Demos](https://github.com/etrevol/vvkit/wiki/Demos)**: Explanation of the Python verification suites.
- **[Verification Recipes](https://github.com/etrevol/vvkit/wiki/Verification-Recipes)**: Organised by the question you are answering — what order is my scheme, does my budget close, how do I manufacture a solution.
- **[Athena++ Plugin](https://github.com/etrevol/vvkit/wiki/Athena++-Plugin)**: Reference for the Athena++ plugin, and the traps that have silently corrupted real studies.
- **[Plugins and Adapters](https://github.com/etrevol/vvkit/wiki/Plugins-and-Adapters)**: How to write your own adapter for any C/C++/Fortran numerical solver.

---

## Key Features

- **Symbolic MMS Engine**: Automatic derivation of non-trivial source terms $S = L(u_m)$, boundary data, and initial conditions from SymPy PDE operator definitions. Supports **positivity exclusions** (`mms.positivity_exclude`) so legitimately signed components do not fail robust checks.
- **Multi-Language Code Emitters**: Automatic code emission of manufactured source terms to **Python**, **C**, and **C++** with mathematical standard library compatibility.
- **Rigorous Order of Accuracy**:
  - Pairwise order and log-log **Least-Squares fit** with standard error and $R^2$.
  - **Roache transcendental root-finding** for non-constant grid refinement ratios $r = h_i / h_j$.
  - **Gauss-Legendre cell-averaging** ($\geq$ 4th-order quadrature) to prevent $O(h^2)$ capping on Finite Volume solvers.
  - **Tolerance modes** (`symmetric` or `min_order`) so a scheme converging faster than expected is not failed.
- **ASME V&V 20 Compliance**:
  - Grid Convergence Index ($\text{GCI}_{\text{fine}}$) with automatic safety factor selection ($F_s = 1.25$ vs $F_s = 3.0$).
  - Asymptotic range indicator ($R$) and convergence state classification ($R_c$: Monotonic, Oscillatory, Divergent).
  - Round-off error floor detection to exclude noise from asymptotic convergence slopes.
- **Universal Solver Adapters**:
  - `CallableAdapter`: Direct in-process Python solver functions.
  - `CommandAdapter`: External executable solvers driven via Jinja2 templated input files in isolated temporary workdirs.
  - Built-in readers for **NumPy (`.npz`)**, **HDF5 (`.h5`)**, **CSV**, **Text**, and custom callables via entry points.
- **Athena++ Dedicated Plugin**:
  - Seamless, zero-configuration bridging between Windows and WSL for native compilation and execution.
  - **Build guard** refuses to compile in a dirty source tree or with a mismatched build state unless explicitly allowed.
  - Automatic `pathlib`-based output discovery and intelligent column mapping for Athena++ `.tab` dumps.
  - `.hst` history parsing, so a study can follow a quantity over time rather than only at the end.
  - Stale output cleared before each run, because Athena++ appends to its history and numbers dumps in sequence — a reused directory otherwise mixes two runs with nothing to show for it.
- **Conservation & Invariant Checks**: Time-series discrete budget closure monitoring to pinpoint the exact time step where conservation departs from its bound, with `roundoff`, `absolute` and `relative` tolerances, unit reconciliation between a total and a rate, and a warning when the verdict is limited by the solver's output cadence rather than by the solver.
- **Per-field measurement**: a system of equations is measured variable by variable, each against its own manufactured solution, instead of collapsing to whichever one came first.
- **Coordinate reduction**: `study.reduce_over` volume-averages chosen coordinates before the norms, so an axisymmetric problem can be judged on its profile rather than on the full field.
- **Concurrent sweeps**: `--jobs N` runs cases in parallel, finest grid first.
- **Cached cases**: a case whose rendered input and binary are unchanged is read back rather than recomputed, so editing a tolerance does not cost the whole ladder again. `--force` and `--only` for when it should.
- **`vv dry-run`**: check a configuration and see the cases, fields and report destinations it resolves to, without constructing an adapter — which for the Athena++ plugin means compiling the solver.
- **Python API**: `vvkit.api.run_study(config) -> StudyResultSummary` returns the result instead of printing it, so a study can be driven from a notebook or another tool.
- **Strict configuration**: an unknown key is an error that names the closest valid one, not something silently discarded.
- **CI-Ready Reporting**: Offline-capable HTML reports, machine-readable JSON contracts (`schema_version: 1`), and JUnit XML for continuous integration pipelines. Render HTML to `working`, `thesis`, `oss`, or `ci` profiles. **Solver provenance** (executable SHA-256, git revision, configure line, and per-case cost table) is embedded in every report.
- **Campaigns**: `vv campaign run` and `report` over a listing of studies to produce a unified index and verdict matrix, deriving verdicts dynamically and detecting stale runs automatically.
- **Pytest Integration**: `@pytest.mark.convergence(case="...")` collects a study as a test, failing it with the norms that missed their order and any budget that did not close. Opt-in via `--vvkit-run`, since a study invokes a solver.

---

## Quickstart

Detailed setup instructions are available in the [Wiki Setup Guide](https://github.com/etrevol/vvkit/wiki/Home). 

If you already have `uv` installed, simply:

```bash
# Clone the repository with its wiki submodule
git clone --recurse-submodules https://github.com/etrevol/vvkit.git
cd vvkit

# Install dependencies and sync virtual environment
uv sync

# Run the full internal Python demonstration suite
uv run python examples/demo/run_pitch.py --auto

# Or run multiple studies via a campaign matrix
uv run vv campaign run my_campaign.yaml
```

The reports will be written to `examples/demo/workdir_{case_name}/reports/`. They support multiple rendering profiles (e.g., `--profile thesis` for print-safe figures). Open the `.html` files in any web browser: each is self-contained, with its convergence figure embedded, so it can be sent to someone without the tool installed.

---

## License

`vvkit` is licensed under the **Apache-2.0 License**. See [LICENSE](LICENSE) for details.
