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
from vvkit.api import plan_study, run_study
from vvkit.config import ConfigError, load_config
from vvkit.convergence import compute_gci, compute_least_squares_order
from vvkit.convergence.gci import ConvergenceState, GCIResult
from vvkit.convergence.order import compute_pairwise_order
from vvkit.mms.emitters import emit_c_source, emit_cpp_source, emit_python_source
from vvkit.norms.norms import compute_l1_norm, compute_l2_norm, compute_linf_norm
from vvkit.norms.quadrature import cell_bounds_from_domain
from vvkit.report.emitters import (
    ConservationResultSummary,
    EnvironmentInfo,
    GCITableRow,
    MMSDiagnostics,
    NormResultSummary,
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
)
console = Console()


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
    config_path: Annotated[Path, typer.Option(help="Path to vvcase.yaml")] = Path("vvcase.yaml"),
    workdir_base: Annotated[Path, typer.Option(help="Base working directory")] = Path("workdir"),
    jobs: Annotated[int, typer.Option("--jobs", "-j", help="Cases to run at once (0 = one per CPU)")] = 1,
) -> None:
    """Run a verification study from a configuration file."""
    if not config_path.exists():
        console.print(f"[bold red]Error:[/] Configuration file {config_path} not found.")
        raise typer.Exit(code=1)

    console.print(f"[cyan]Loading configuration from {config_path}...[/cyan]")
    try:
        config = load_config(config_path)
    except ConfigError as exc:
        console.print(f"[bold red]{escape(str(exc))}[/]")
        raise typer.Exit(code=1) from exc

    summary = run_study(config, config_path, workdir_base, jobs, console=console)

    leaks = [c for c in summary.conservation_results if not c.is_conserved]
    if leaks:
        console.print(
            f"[bold red]  -> {len(leaks)} conservation check(s) failed; "
            f"the study fails regardless of the observed order.[/]"
        )
    if not summary.passed:
        raise typer.Exit(code=1)


@app.command(name="mms")
def generate_mms(
    config_path: Annotated[Path, typer.Option(help="Path to vvcase.yaml")] = Path("vvcase.yaml"),
    language: Annotated[str, typer.Option(help="Target language (c, cpp, python)")] = "c",
    output: Annotated[Path, typer.Option(help="Output source file")] = Path("mms_source.c"),
) -> None:
    """Generate MMS source terms from a configuration file."""
    if not config_path.exists():
        console.print(f"[bold red]Error:[/] Configuration file {config_path} not found.")
        raise typer.Exit(code=1)

    config = load_config(config_path)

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

        from vvkit.mms.preset import check_domain_positivity
        
        all_syms = prob.variables.copy()
        if prob.time_var and prob.time_var not in all_syms:
            all_syms.append(prob.time_var)
            
        domain_bounds = {}
        for s in all_syms:
            if str(s) in config.mms.domain:
                domain_bounds[str(s)] = tuple(config.mms.domain[str(s)])
                
        if isinstance(prob_or_dict, dict):
            is_positive = all(check_domain_positivity(p.manufactured_sol, symbols=all_syms, domain=domain_bounds) for p in prob_or_dict.values())
            op_expr = {k: p.source_term for k, p in prob_or_dict.items()}
        else:
            is_positive = check_domain_positivity(
                prob.manufactured_sol,
                symbols=all_syms,
                domain=domain_bounds,
            )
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
) -> None:
    """Regenerate reports from a saved JSON contract."""
    import json
    if not json_path.exists():
        console.print(f"[bold red]Error:[/] JSON file {json_path} not found.")
        raise typer.Exit(code=1)

    data = json.loads(json_path.read_text(encoding="utf-8"))
    summary_data = data["summary"]
    # We must deserialize the nested norms objects explicitly or let the class do it.
    if "norms" in summary_data:
        summary_data["norms"] = [NormResultSummary(**ns) for ns in summary_data["norms"]]
        
    # Handle plot path string
    if summary_data.get("plot_image_path"):
        summary_data["plot_image_path"] = Path(summary_data["plot_image_path"])

    summary = StudyResultSummary(**summary_data)

    emit_html_report(summary, output_dir / f"{summary.name}.html")
    emit_junit_xml(summary, output_dir / f"{summary.name}.xml")
    console.print(f"[green]Reports successfully regenerated in {output_dir}/[/green]")


@app.command()
def baseline_update(
    json_path: Annotated[Path, typer.Argument(help="Path to current study JSON result")],
) -> None:
    """Update regression baselines with the current study result."""
    import json
    if not json_path.exists():
        console.print(f"[bold red]Error:[/] JSON file {json_path} not found.")
        raise typer.Exit(code=1)

    data = json.loads(json_path.read_text(encoding="utf-8"))
    name = data["summary"]["name"]

    baselines_dir = Path("baselines")
    baselines_dir.mkdir(exist_ok=True)
    baseline_path = baselines_dir / f"{name}_baseline.json"

    if baseline_path.exists():
        typer.confirm(f"Baseline {baseline_path} already exists. Overwrite?", abort=True)

    shutil.copy(json_path, baseline_path)
    console.print(f"[green]Baseline updated at {baseline_path}[/green]")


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


def main() -> None:
    app()


if __name__ == "__main__":
    main()
