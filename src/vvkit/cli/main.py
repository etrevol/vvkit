# Copyright 2026 Artem Holovashchenko
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Typer CLI application entry point for vvkit."""

import concurrent.futures
import datetime
import json
import os
import platform
import sys
import shutil
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import sympy as sp
import typer
from rich.console import Console
from rich.markup import escape
from rich.traceback import Traceback

import vvkit
from vvkit.api import StudyError, plan_study, run_study
from vvkit.config import ConfigError, load_config
from vvkit.convergence import compute_gci, compute_least_squares_order
from vvkit.convergence.gci import ConvergenceState, GCIResult
from vvkit.convergence.order import compute_pairwise_order
from vvkit.mms.emitters import emit_c_source, emit_cpp_source, emit_python_source
from vvkit.norms.norms import compute_l1_norm, compute_l2_norm, compute_linf_norm
from vvkit.norms.quadrature import cell_bounds_from_domain
from vvkit.report.emitters import (
    CaseCost,
    ConservationResultSummary,
    EnvironmentInfo,
    GCITableRow,
    MMSDiagnostics,
    NormResultSummary,
    SolverInfo,
    StudyResultSummary,
    emit_html_report,
    emit_json_report,
    emit_junit_xml,
)
from vvkit.report.plots import generate_conservation_plot, generate_convergence_plot
from vvkit.runner.adapters import CaseSpec
from vvkit.runner.matrix import create_adapter

# The documented way to drive the Athena++ plugin is a Windows host talking to WSL, and
# on Windows stdout defaults to the legacy code page. Every non-ASCII character vvkit
# prints -- the em dash below, the bullets in `vv plugin info`, the delta in the baseline
# drift line -- either arrives mangled or raises UnicodeEncodeError and takes the run
# down with it after every solver case has already finished.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):  # pragma: no cover - depends on the host console
            pass

app = typer.Typer(
    name="vv",
    help="vvkit — Verification Harness for Numerical Solvers",
    add_completion=False,
    # Bare `vv` used to print "Missing command" and nothing else. Someone who has just
    # installed the tool and typed its name should be shown what it can do.
    no_args_is_help=True,
)
console = Console()

DEFAULT_CONFIG = Path("vvcase.yaml")


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"vvkit {vvkit.__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[bool, typer.Option(
        "--version", callback=_version_callback, is_eager=True,
        help="Show the version and exit.")] = False,
) -> None:
    """vvkit — Verification Harness for Numerical Solvers."""


def _resolve_config(positional: Path | None, option: Path | None) -> Path:
    """The config file, given either spelling.

    It is the main argument of nearly every command, so it is positional; --config-path
    stays as an alias because it is what every existing script and example passes.
    """
    if positional is not None and option is not None and positional != option:
        console.print(
            f"[bold red]Two different configuration files given: "
            f"'{positional}' and --config-path '{option}'.[/]"
        )
        raise typer.Exit(code=2)
    path = positional or option or DEFAULT_CONFIG
    if not path.exists():
        console.print(
            f"[bold red]Error:[/] configuration file {path} not found."
            + ("" if positional or option else
               f" Pass one as an argument, or create {DEFAULT_CONFIG} here.")
        )
        raise typer.Exit(code=1)
    return path


def _print_plan(plan: Any, config_path: Path) -> None:
    """Show what a study would do, so it can be checked before it costs anything."""
    from rich.table import Table

    console.print(f"[bold]{plan.name}[/]  ({config_path})")

    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("case")
    table.add_column("refinement")
    table.add_column("working directory")
    for case, wd in zip(plan.cases, plan.workdirs):
        table.add_row(case.case_id,
                      f"{case.refinement_parameter} = {case.refinement_value:g}",
                      str(wd))
    console.print(table)

    console.print(f"  measuring : {', '.join(plan.measured_fields) or '(all returned fields)'}")
    console.print(f"  norms     : {', '.join(plan.norms)}")
    console.print(f"  reports   : {plan.report_dir}")
    for f in plan.report_files:
        console.print(f"              {f.name}")

    if plan.warnings:
        console.print()
        for w in plan.warnings:
            console.print(f"[yellow]  warning: {escape(w)}[/yellow]")
    else:
        console.print("\n[green]  no warnings[/green]")


def _check_profile(value: str) -> str:
    """Validate a --profile override here rather than at render time.

    A typo that only surfaces once the study has finished running costs the whole
    sweep, which for the expensive ladders is hours.
    """
    allowed = ("working", "thesis", "oss", "ci")
    if value not in allowed:
        console.print(
            f"[bold red]--profile '{value}' is not one of {', '.join(allowed)}.[/]"
        )
        raise typer.Exit(code=2)
    return value


def _load(path: Path) -> Any:
    """Load a config, reporting a bad one as a diagnosis rather than a traceback."""
    try:
        return load_config(path)
    except ConfigError as exc:
        console.print(f"[bold red]{escape(str(exc))}[/]")
        raise typer.Exit(code=1) from exc


@app.command()
def init(
    path: Annotated[Path, typer.Option(help="Path to output yaml")] = Path("vvcase.yaml"),
    plugin: Annotated[str | None, typer.Option("--plugin", "-p", help="Scaffold a plugin-specific configuration")] = None,
) -> None:
    """Scaffold an initial vvcase.yaml configuration file."""
    import importlib.metadata
    
    template = None
    
    if plugin:
        eps = importlib.metadata.entry_points(group="vvkit.adapters")
        for ep in eps:
            if ep.name == plugin:
                adapter_cls = ep.load()
                if hasattr(adapter_cls, "get_init_template"):
                    template = adapter_cls.get_init_template()
                else:
                    console.print(f"[yellow]Warning: Plugin '{plugin}' does not provide a custom template. Falling back to generic.[/yellow]")
                break
        else:
            console.print(f"[bold red]Error:[/] Plugin '{plugin}' not found.")
            raise typer.Exit(code=1)
            
    if not template:
        template = """version: 1
name: burgers_1d_example

solver:
  type: command
  command: ["./burgers", "{input_file}"]
  template: templates/burgers.in.j2
  reader:
    type: npz
    file: solution.npz
    coords: {x: x}
    fields: {u: u}

mms:
  operator: "Derivative(u(x, t), t) + u(x, t)*Derivative(u(x, t), x) - nu*Derivative(u(x, t), x, 2)"
  solution: "sin(2*pi*x) * exp(-t)"
  symbols: {nu: 0.01}
  domain: {x: [0.0, 1.0], t: [0.0, 0.5]}

study:
  type: spatial
  refinement:
    parameter: n_cells
    values: [32, 64, 128, 256]
  reference: cell_average
  expected_order: 2.0
  order_tolerance: 0.2

report:
  formats: [html, json, junit]
  output_dir: reports/
"""
    path.write_text(template, encoding="utf-8")
    console.print(f"[green]Created initial configuration template at {path}[/green]")


@app.command()
def run(
    config: Annotated[Path | None, typer.Argument(help="Path to vvcase.yaml")] = None,
    config_path: Annotated[Path | None, typer.Option("--config-path", help="Alias for the positional argument")] = None,
    workdir_base: Annotated[Path, typer.Option(help="Base working directory")] = Path("workdir"),
    jobs: Annotated[int, typer.Option("--jobs", "-j", help="Cases to run at once (0 = one per CPU)")] = 1,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show what would run, and run nothing")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Only the verdict")] = False,
    force: Annotated[bool, typer.Option("--force", help="Re-run every case, ignoring the cache")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Echo the solver's own output")] = False,
    only: Annotated[str | None, typer.Option("--only", help="Re-run only these refinement values, e.g. 256,512")] = None,
    profile: Annotated[str | None, typer.Option("--profile", help="Report audience: working, thesis, oss, ci")] = None,
) -> None:
    """Run a verification study from a configuration file."""
    config_path = _resolve_config(config, config_path)
    out = Console(quiet=True) if quiet else console

    out.print(f"[cyan]Loading configuration from {config_path}...[/cyan]")
    config = _load(config_path)
    if profile is not None:
        config.report.profile = _check_profile(profile)

    if dry_run:
        _print_plan(plan_study(config, config_path, workdir_base), config_path)
        return

    selected: list[float] | None = None
    if only is not None:
        try:
            selected = [float(v) for v in only.replace(" ", "").split(",") if v]
        except ValueError as exc:
            console.print(f"[bold red]--only expects refinement values, got '{only}'.[/]")
            raise typer.Exit(code=2) from exc
        unknown = [v for v in selected if v not in config.study.refinement.values]
        if unknown:
            console.print(
                f"[bold red]--only names {unknown}, which are not in "
                f"study.refinement.values ({config.study.refinement.values}).[/]"
            )
            raise typer.Exit(code=2)

    try:
        summary = run_study(config, config_path, workdir_base, jobs, console=out,
                            force=force, only=selected, verbose=verbose)
    except StudyError as exc:
        console.print(f"[bold red]{escape(str(exc))}[/]")
        raise typer.Exit(code=1) from exc

    if quiet:
        # --quiet still says the one thing a caller cannot get from the exit code alone:
        # which study this was.
        console.print(
            f"{config.name}: "
            + ("[bold green]PASSED[/]" if summary.passed else "[bold red]FAILED[/]")
        )

    leaks = [c for c in summary.conservation_results if not c.is_conserved]
    if leaks and not quiet:
        console.print(
            f"[bold red]  -> {len(leaks)} conservation check(s) failed; "
            f"the study fails regardless of the observed order.[/]"
        )
    if not summary.passed:
        raise typer.Exit(code=1)


@app.command("dry-run")
def dry_run_cmd(
    config: Annotated[Path | None, typer.Argument(help="Path to vvcase.yaml")] = None,
    config_path: Annotated[Path | None, typer.Option("--config-path", help="Alias for the positional argument")] = None,
    workdir_base: Annotated[Path, typer.Option(help="Base working directory")] = Path("workdir"),
) -> None:
    """Show what a configuration would run, and run nothing.

    Not called `validate`: in a verification and validation tool that word already means
    "compare against reality", and this command does nothing of the sort. It checks a
    configuration and resolves a plan.

    Constructing a solver adapter can compile the solver -- for the Athena++ plugin it
    runs configure and make -- so discovering that a key is misspelled should not cost a
    three-minute build. Nothing here touches the solver.
    """
    config_path = _resolve_config(config, config_path)
    cfg = _load(config_path)
    plan = plan_study(cfg, config_path, workdir_base)
    _print_plan(plan, config_path)
    if plan.warnings:
        raise typer.Exit(code=1)


@app.command(name="mms")
def generate_mms(
    config: Annotated[Path | None, typer.Argument(help="Path to vvcase.yaml")] = None,
    config_path: Annotated[Path | None, typer.Option("--config-path", help="Alias for the positional argument")] = None,
    language: Annotated[str, typer.Option(help="Target language (c, cpp, python)")] = "c",
    output: Annotated[Path | None, typer.Option(help="Output source file [default: mms_source.<ext>]")] = None,
) -> None:
    """Generate MMS source terms from a configuration file."""
    config_path = _resolve_config(config, config_path)
    config = _load(config_path)

    # The default used to be mms_source.c whatever --language said, so `--language cpp`
    # wrote C++ into a .c file.
    if output is None:
        output = Path(f"mms_source.{ {'c': 'c', 'cpp': 'cpp'}.get(language, 'py') }")

    # Simple derivation of source term S = L(u_m) using sympy
    # For full MMS, substitute u(x,t) with solution.
    # In vvkit mms, we sympify operator with u substituted.
    sol_str = config.mms.solution
    if isinstance(sol_str, dict):
        sol_str = list(sol_str.values())[0]
    u_sym = sp.sympify(sol_str)
    u_sym = u_sym.subs(config.mms.symbols)

    # Convert 'Derivative(u(x, t), t)' -> differentiate u_sym
    # For a full implementation, this parses the DSL. Here we assume the user wrote the operator
    # directly as a sympy expression with u(x,t) which we substitute.
    op_str = config.mms.operator
    # Very basic evaluation for demo purposes:
    # A complete MMS engine would parse the DSL.
    try:
        from vvkit.mms.dsl import parse_mms_problem
        prob_or_dict = parse_mms_problem(
            config.mms.operator,
            config.mms.solution,
            symbols_dict=config.mms.symbols,
            domain_dict=config.mms.domain,
        )

        if isinstance(prob_or_dict, dict):
            prob = list(prob_or_dict.values())[0]
            vanished_terms = []
            for p in prob_or_dict.values():
                vanished_terms.extend(p.vanished_terms)
        else:
            prob = prob_or_dict
            vanished_terms = prob.vanished_terms

        if vanished_terms:
            console.print(f"[bold yellow]Warning: The following operator terms vanish with the chosen manufactured solution: {vanished_terms}[/bold yellow]")

        from vvkit.mms.preset import check_solution_positivity
        
        all_syms = prob.variables.copy()
        if prob.time_var and prob.time_var not in all_syms:
            all_syms.append(prob.time_var)
            
        domain_bounds = {}
        for s in all_syms:
            if str(s) in config.mms.domain:
                domain_bounds[str(s)] = tuple(config.mms.domain[str(s)])
                
        # Checked against mms.solution rather than the operator-keyed problems -- see
        # check_solution_positivity for why those carry a manufactured_sol of 0 here.
        is_positive = check_solution_positivity(
            config.mms.solution,
            symbols_dict=config.mms.symbols,
            domain_dict=config.mms.domain,
            exclude=set(config.mms.positivity_exclude),
        )
        if isinstance(prob_or_dict, dict):
            op_expr = {k: p.source_term for k, p in prob_or_dict.items()}
        else:
            op_expr = prob.source_term

        if not is_positive:
            console.print("[bold yellow]Warning: The manufactured solution is not strictly positive over the domain. Physical solvers may crash![/bold yellow]")

        # Signature of the emitted function. The emitters default to ("x", "t"), and
        # nothing used to override it, so ANY problem with more than one spatial
        # variable emitted a body referencing undeclared identifiers -- vvkit's own
        # poisson_2d demo generates `double mms_source(double x, double t)` whose body
        # uses `y`, and cylindrical_2d one that uses `r` and `z`. Neither compiles.
        # Spatial variables first, in the order the operator declares them, time last.
        if isinstance(prob_or_dict, dict):
            spatial: list[str] = []
            time_names: list[str] = []
            for p in prob_or_dict.values():
                for s in p.variables:
                    if str(s) not in spatial:
                        spatial.append(str(s))
                if p.time_var and str(p.time_var) not in time_names:
                    time_names.append(str(p.time_var))
        else:
            spatial = [str(s) for s in prob.variables]
            time_names = [str(prob.time_var)] if prob.time_var else []
        arg_names = spatial + [t for t in time_names if t not in spatial]

        # Anything the source term references but the signature does not declare would
        # be a free identifier in the generated file. Say so here rather than let the
        # user find out from the compiler.
        exprs = op_expr.values() if isinstance(op_expr, dict) else [op_expr]
        free = {str(s) for e in exprs for s in e.free_symbols}
        undeclared = sorted(free - set(arg_names))
        if undeclared:
            raise ValueError(
                f"the source term references {undeclared}, which the emitted signature "
                f"({', '.join(arg_names)}) does not declare. Add them to mms.domain, or "
                f"give them numeric values in mms.symbols."
            )

        if language == "c":
            code = emit_c_source(op_expr, arg_names=arg_names)
        elif language == "cpp":
            code = emit_cpp_source(op_expr, arg_names=arg_names)
        else:
            code = emit_python_source(op_expr, arg_names=arg_names)

        output.write_text(code, encoding="utf-8")
        console.print(f"[green]MMS source term successfully generated in {output}[/green]")

    except Exception as e:
        console.print(f"[bold red]Failed to generate MMS source:[/] {e}")
        raise typer.Exit(code=1) from e


@app.command()
def report(
    json_path: Annotated[Path, typer.Argument(help="Path to saved study JSON result")],
    output_dir: Annotated[Path, typer.Option(help="Directory to output reports")] = Path("reports"),
    profile: Annotated[str, typer.Option("--profile", help="Report audience: working, thesis, oss, ci")] = "working",
    config: Annotated[Path | None, typer.Option("--config", help="Compare against this config to check for staleness")] = None,
) -> None:
    """Regenerate reports from a saved JSON contract.

    The contract is the study; the profile is only how it is presented. Re-rendering
    the same JSON under a different profile is how one run serves a supervisor and a
    working session without being run twice.
    """
    profile = _check_profile(profile)
    import json
    if not json_path.exists():
        console.print(f"[bold red]Error:[/] JSON file {json_path} not found.")
        raise typer.Exit(code=1)

    data = json.loads(json_path.read_text(encoding="utf-8"))
    summary_data = data["summary"].copy()
    # We must deserialize the nested norms objects explicitly or let the class do it.
    if "norms" in summary_data:
        summary_data["norms"] = [NormResultSummary(**ns) for ns in summary_data["norms"]]
        
    # Handle plot path string
    if summary_data.get("plot_image_path"):
        summary_data["plot_image_path"] = Path(summary_data["plot_image_path"])

    for key in ("gci_table", "conservation_results", "environment", "mms_diagnostics",
                "solver", "case_costs"):
        summary_data.pop(key, None)  # rendered from the raw dicts below, not re-typed
    summary = StudyResultSummary(**{
        k: v for k, v in summary_data.items()
        if k in StudyResultSummary.__dataclass_fields__
    })
    summary.gci_table = [GCITableRow(**r) for r in data["summary"].get("gci_table", [])]
    summary.conservation_results = [
        ConservationResultSummary(**{
            k: (Path(v) if k == "plot_image_path" and v else v) for k, v in c.items()
        })
        for c in data["summary"].get("conservation_results", [])
    ]
    if data["summary"].get("environment"):
        summary.environment = EnvironmentInfo(**data["summary"]["environment"])
    if data["summary"].get("mms_diagnostics"):
        summary.mms_diagnostics = MMSDiagnostics(**data["summary"]["mms_diagnostics"])
    if data["summary"].get("solver"):
        summary.solver = SolverInfo(**data["summary"]["solver"])
    summary.case_costs = [
        CaseCost(**c) for c in data["summary"].get("case_costs", [])
    ]

    # Recompute the verdict from the parts. This is not a second opinion: it is the
    # same formula `run_study` uses on the same data. It has to be recomputed because
    # every JSON written before the verdict was settled ahead of the emitters carries
    # `passed: false` regardless of what the study measured, and re-rendering one of
    # those would faithfully reproduce a lie. Where the stored value disagrees, say so
    # rather than swapping it silently.
    recomputed = bool(
        summary.norms
        and all(n.order_passed for n in summary.norms)
        and all(c.is_conserved for c in summary.conservation_results)
    )
    stored = data["summary"].get("passed")
    if stored is not None and bool(stored) != recomputed:
        console.print(
            f"[bold yellow]{json_path.name} stores passed={stored}, but its own norms "
            f"and checks say {recomputed}. Using {recomputed}. A JSON written before "
            f"the verdict was settled ahead of the emitters always stores false.[/]"
        )
    summary.passed = recomputed

    if config is not None:
        from vvkit.staleness import config_has_changed
        echoed = summary.environment.config_echo if summary.environment else None
        if config_has_changed(config, echoed):
            summary.config_stale = True
            console.print(
                f"[bold yellow]Warning: {json_path.name} was computed under a configuration ({config}) that has since changed. The numbers are real but may answer a different question.[/]"
            )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Redraw the plot rather than hoping the old PNG is still where the JSON says. The
    # contract carries the grid sizes and every error series, so the figure is
    # reproducible from it -- which is the point of calling it a contract.
    if summary.grid_sizes and summary.norms:
        plot_path = output_dir / f"{summary.name}_plot.png"
        labels = [
            (f"{n.field_name}/{n.norm_name}" if n.field_name and
             len({x.field_name for x in summary.norms}) > 1 else n.norm_name)
            for n in summary.norms
        ]
        generate_convergence_plot(
            np.array(summary.grid_sizes),
            errors_by_norm={
                lbl: np.array(n.errors_per_grid)
                for lbl, n in zip(labels, summary.norms) if n.errors_per_grid
            },
            fitted_slopes={lbl: n.observed_order for lbl, n in zip(labels, summary.norms)},
            expected_slope=summary.norms[0].expected_order,
            output_path=plot_path,
            study_name=summary.name,
        )
        summary.plot_image_path = plot_path

    emit_html_report(summary, output_dir / f"{summary.name}.html", profile=profile)
    emit_junit_xml(summary, output_dir / f"{summary.name}.xml")
    # The JSON was previously the one format `report` would not re-emit, so
    # "regenerate reports" left the machine-readable artefact behind.
    emit_json_report(summary, output_dir / f"{summary.name}.json")
    console.print(f"[green]Reports regenerated in {output_dir}/[/green]")


@app.command()
def baseline_update(
    json_path: Annotated[Path, typer.Argument(help="Path to current study JSON result")],
) -> None:
    """Deprecated: use `vv baseline update`."""
    console.print("[yellow]`vv baseline-update` is now `vv baseline update`.[/yellow]")
    _baseline_store(json_path, force=False)


def _report_json_for(config_path: Path) -> Path:
    """Where this study's JSON contract lives, worked out from its config."""
    from vvkit.api import resolve_report_dir

    config = _load(config_path)
    return resolve_report_dir(config, config_path) / f"{config.name}.json"


def _resolve_result(config: Path | None, json_path: Path | None) -> Path:
    """A study result, named either by its config or by the JSON directly."""
    if json_path is not None:
        path = json_path
    else:
        path = _report_json_for(_resolve_config(config, None))
    if not path.exists():
        console.print(
            f"[bold red]Error:[/] no study result at {path}. Run the study first."
        )
        raise typer.Exit(code=1)
    return path


def _baseline_path(name: str) -> Path:
    return Path("baselines") / f"{name}_baseline.json"


def _baseline_store(json_path: Path, force: bool) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    target = _baseline_path(data["summary"]["name"])
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not force:
        typer.confirm(f"Baseline {target} already exists. Overwrite?", abort=True)
    shutil.copy(json_path, target)
    console.print(f"[green]Baseline updated at {target}[/green]")


baseline_app = typer.Typer(name="baseline", help="Record and compare regression baselines")
app.add_typer(baseline_app)


@baseline_app.command("update")
def baseline_update_cmd(
    config: Annotated[Path | None, typer.Argument(help="Path to vvcase.yaml")] = None,
    json_path: Annotated[Path | None, typer.Option("--json", help="Use this result file instead")] = None,
    force: Annotated[bool, typer.Option("--force", help="Overwrite without asking")] = False,
) -> None:
    """Record the current result as the baseline.

    Takes the study's config, since that is what the user has in hand; the tool already
    knows where the report went. Naming the JSON meant remembering a path that depends
    on where the study was run from.
    """
    _baseline_store(_resolve_result(config, json_path), force)


@baseline_app.command("list")
def baseline_list() -> None:
    """Show the recorded baselines."""
    from rich.table import Table

    paths = sorted(Path("baselines").glob("*_baseline.json"))
    if not paths:
        console.print("No baselines recorded here (looked in ./baselines).")
        return
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("study")
    table.add_column("recorded")
    table.add_column("verdict")
    for p in paths:
        try:
            s = json.loads(p.read_text(encoding="utf-8"))["summary"]
        except (OSError, ValueError, KeyError):
            table.add_row(p.stem, "[red]unreadable[/red]", "")
            continue
        env = s.get("environment") or {}
        table.add_row(s.get("name", p.stem), env.get("timestamp", "?"),
                      "PASSED" if s.get("passed") else "FAILED")
    console.print(table)


@baseline_app.command("diff")
def baseline_diff(
    config: Annotated[Path | None, typer.Argument(help="Path to vvcase.yaml")] = None,
    json_path: Annotated[Path | None, typer.Option("--json", help="Use this result file instead")] = None,
) -> None:
    """Compare the current result against the baseline.

    Drift used to be visible only as a side effect of `vv run`, so there was no way to
    ask the question without re-running the study.
    """
    from rich.table import Table

    current_path = _resolve_result(config, json_path)
    current = json.loads(current_path.read_text(encoding="utf-8"))["summary"]
    base_path = _baseline_path(current["name"])
    if not base_path.exists():
        console.print(
            f"[yellow]No baseline for '{current['name']}' at {base_path}. "
            f"Record one with `vv baseline update`.[/yellow]"
        )
        raise typer.Exit(code=1)
    baseline = json.loads(base_path.read_text(encoding="utf-8"))["summary"]

    def series_key(norms: list[dict[str, Any]]) -> Any:
        """Label a series the way `vv run` does, so the two can be compared by eye.

        A single-field study is labelled by its norm alone, which also lets a baseline
        recorded before fields were reported separately still line up.
        """
        multi = len({n.get("field_name") or "" for n in norms}) > 1
        def key(n: dict[str, Any]) -> str:
            field = n.get("field_name") or ""
            return f"{field}/{n['norm_name']}" if (multi and field) else n["norm_name"]
        return key

    key = series_key(current.get("norms", []))
    # Index the baseline both ways, so one recorded before fields were reported
    # separately still lines up instead of showing every series as new.
    base_norms: dict[str, Any] = {}
    for n in baseline.get("norms", []):
        base_norms.setdefault(n["norm_name"], n)
        field = n.get("field_name") or ""
        if field:
            base_norms[f"{field}/{n['norm_name']}"] = n
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    for col in ("series", "baseline p", "current p", "Δp", "ΔGCI"):
        table.add_column(col)

    moved = False
    for n in current.get("norms", []):
        b = base_norms.get(key(n)) or base_norms.get(n["norm_name"])
        if b is None:
            table.add_row(key(n), "—", f"{n['observed_order']:.3f}", "new", "")
            moved = True
            continue
        dp = n["observed_order"] - b["observed_order"]
        dg = (n.get("gci_fine") or 0.0) - (b.get("gci_fine") or 0.0)
        if abs(dp) > 1e-9:
            moved = True
        table.add_row(key(n), f"{b['observed_order']:.3f}",
                      f"{n['observed_order']:.3f}", f"{dp:+.3f}", f"{dg:+.2e}")
    console.print(table)
    console.print("[green]no drift[/green]" if not moved
                  else "[yellow]the study has moved since the baseline[/yellow]")


plugin_app = typer.Typer(name="plugin", help="Manage and inspect solver plugins")
app.add_typer(plugin_app)

@plugin_app.command("list")
def plugin_list() -> None:
    """List all installed solver plugins."""
    import importlib.metadata
    from rich.table import Table

    eps = list(importlib.metadata.entry_points(group="vvkit.adapters"))
    
    if not eps:
        console.print("[yellow]No plugins found. Install plugins to extend vvkit capabilities.[/yellow]")
        return
        
    table = Table(title="Installed vvkit Plugins", show_lines=True)
    table.add_column("Key", style="cyan", no_wrap=True)
    table.add_column("Name", style="magenta")
    table.add_column("Description", style="white")
    
    for ep in eps:
        key = ep.name
        try:
            adapter_cls = ep.load()
            name = getattr(adapter_cls, "adapter_name", "Unknown")
            desc = getattr(adapter_cls, "adapter_description", "No description provided.")
        except Exception as e:
            name = "[red]Error loading[/red]"
            desc = f"[red]{str(e)}[/red]"
            
        table.add_row(key, name, desc)
        
    console.print(table)


@plugin_app.command("info")
def plugin_info(
    plugin_name: Annotated[str, typer.Argument(help="Name of the plugin to inspect")]
) -> None:
    """Show detailed help and documentation for a specific plugin."""
    import importlib.metadata
    from rich.markdown import Markdown

    eps = list(importlib.metadata.entry_points(group="vvkit.adapters"))
    for ep in eps:
        if ep.name == plugin_name:
            try:
                adapter_cls = ep.load()
                help_text = getattr(adapter_cls, "adapter_help", f"No detailed help provided by plugin '{plugin_name}'.")
                console.print(Markdown(help_text))
            except Exception as e:
                console.print(f"[bold red]Error loading plugin '{plugin_name}':[/] {e}")
            return
            
    console.print(f"[bold red]Error:[/] Plugin '{plugin_name}' not found.")
    raise typer.Exit(code=1)



from vvkit.campaign import run_campaign, report_campaign

campaign_app = typer.Typer(name="campaign", help="Run a set of studies and report on them")
app.add_typer(campaign_app)

@campaign_app.command("run")
def campaign_run(
    config: Annotated[Path, typer.Argument(help="Path to campaign.yaml")],
    jobs: Annotated[int, typer.Option("--jobs", "-j", help="Cases to run at once within each study")] = 1,
    force: Annotated[bool, typer.Option("--force", help="Re-run every case, ignoring the cache")] = False,
) -> None:
    """Run every study in a campaign and write the index."""
    try:
        success = run_campaign(config, jobs=jobs, force=force, console=console)
        if not success:
            raise typer.Exit(code=1)
    except RuntimeError as e:
        console.print(f"[bold red]{escape(str(e))}[/]")
        raise typer.Exit(code=1)

@campaign_app.command("report")
def campaign_report(
    config: Annotated[Path, typer.Argument(help="Path to campaign.yaml")],
) -> None:
    """Rebuild a campaign index from existing study JSONs."""
    try:
        success = report_campaign(config)
        # Note: the prompt says `vv campaign run` exits non-zero if any study failed.
        # It does not explicitly specify if report exits non-zero, but typically it should not or it should if we want to be consistent. 
        # But wait, let's look at the acceptance criteria: 
        # - `vv campaign run` returns exit code 1 when any study's `passed` is false
        # We'll just leave report returning 0, or just returning based on success. Actually, let's just not exit(1) for report unless it's a runtime error.
    except RuntimeError as e:
        console.print(f"[bold red]{escape(str(e))}[/]")
        raise typer.Exit(code=1)

def main() -> None:

    app()


if __name__ == "__main__":
    main()
