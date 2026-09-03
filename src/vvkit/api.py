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

"""Running a study, as a function you can call.

The CLI used to be the only way in, and it printed its results and raised typer.Exit
rather than returning anything. Anything that wanted the numbers -- the pytest plugin, a
notebook, another tool -- had to invoke the command line, let it serialise the results to
disk, and then read them back, in the same process that had just computed them.

Everything a study does is here; `vvkit.cli` decides how to present it and what to exit
with. That separation is what makes `--dry-run`, `validate`, caching and `--quiet` cheap:
each needs to interrupt at a particular stage, and stages only exist once the work has
stopped being one straight line.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import json
import os
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
from rich.console import Console
from rich.markup import escape

import vvkit
from vvkit.config import VVCaseConfig
from vvkit.convergence import compute_gci, compute_least_squares_order
from vvkit.convergence.diagnostics import diagnose_error_series
from vvkit.convergence.gci import ConvergenceState, GCIResult
from vvkit.convergence.order import compute_pairwise_order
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


class StudyError(RuntimeError):
    """A study could not be carried out. Distinct from a study that ran and failed."""


class SolverFailed(StudyError):
    """The solver returned non-zero for one of the cases."""


@dataclass
class StudyPlan:
    """What a study would do, worked out without touching the solver.

    Constructing an adapter can compile the solver, so everything here is resolved from
    the configuration alone. That is the point: finding out a key is misspelled should
    not cost a three-minute build.
    """

    name: str
    cases: list[CaseSpec]
    workdirs: list[Path]
    report_dir: Path
    report_files: list[Path]
    measured_fields: list[str]
    norms: list[str]
    warnings: list[str] = field(default_factory=list)


def resolve_report_dir(config: VVCaseConfig, config_path: Path | None) -> Path:
    """Where this study's reports belong.

    Relative to the configuration file, not to the current directory. A study is a
    property of its config, so `vv run studies/a/vvcase.yaml` from the repository root
    must not scatter its reports wherever the shell happened to be standing.
    """
    out = Path(config.report.output_dir)
    if out.is_absolute() or config_path is None:
        return out
    return (Path(config_path).resolve().parent / out).resolve()


def plan_study(
    config: VVCaseConfig,
    config_path: Path | None = None,
    workdir_base: Path = Path("workdir"),
) -> StudyPlan:
    """Resolve what would be run, and flag what looks wrong, without running anything."""
    cases = [
        CaseSpec(
            case_id=f"case_{n}",
            refinement_parameter=config.study.refinement.parameter,
            refinement_value=n,
            user_params=config.study.user_params,
        )
        for n in config.study.refinement.values
    ]
    report_dir = resolve_report_dir(config, config_path)
    report_files = [
        report_dir / f"{config.name}.{ext}"
        for fmt, ext in (("html", "html"), ("json", "json"), ("junit", "xml"))
        if fmt in config.report.formats
    ]

    warnings: list[str] = []
    values = list(config.study.refinement.values)
    if len(values) < 3:
        warnings.append(
            f"{len(values)} refinement level(s): a least-squares fit needs three, and a "
            f"GCI needs three grids to measure the order rather than assume it."
        )
    if values != sorted(values) and values != sorted(values, reverse=True):
        warnings.append("refinement values are not monotonic, which makes h ambiguous.")
    if config.solver.template and not Path(config.solver.template).exists():
        warnings.append(f"solver.template '{config.solver.template}' does not exist.")

    fields: list[str] = []
    if config.solver.reader and config.solver.reader.fields:
        fields = list(config.solver.reader.fields)
    elif isinstance(config.solver.plugin_args.get("fields"), dict):
        fields = list(config.solver.plugin_args["fields"].values())
    if isinstance(config.mms.solution, dict) and fields:
        missing = [f for f in fields if f not in config.mms.solution]
        if missing:
            warnings.append(
                f"no mms.solution entry for {missing}; those fields cannot be measured."
            )

    return StudyPlan(
        name=config.name,
        cases=cases,
        workdirs=[workdir_base / c.case_id for c in cases],
        report_dir=report_dir,
        report_files=report_files,
        measured_fields=fields,
        norms=list(config.study.norms),
        warnings=warnings,
    )


CACHE_FILE = ".vvkit-cache.json"

#: How much of a solver's output to echo under --verbose. Enough to see what it decided,
#: not so much that four cases bury the study's own verdict.
ECHO_LINES = 20


def _echo_solver_output(console: Console, result: Any, case_id: str) -> None:
    """Show what the solver said. Its stdout otherwise only ever reaches a file."""
    path = getattr(result, "stdout_path", None)
    if not path or not Path(path).exists():
        return
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return
    console.print(f"[dim]--- {case_id} stdout (last {min(ECHO_LINES, len(lines))} lines)[/dim]")
    for line in lines[-ECHO_LINES:]:
        console.print(f"[dim]  | {escape(line)}[/dim]")


def _cached_result(adapter: Any, case: CaseSpec, workdir: Path) -> Any:
    """A previous run of this exact case, if there is one and it still applies.

    Opt-in per adapter: one that cannot fingerprint what a case computes, or cannot
    re-read its own output, simply never gets a hit. Guessing on its behalf would risk
    reporting stale numbers as fresh, which is worse than re-running.
    """
    marker = Path(workdir) / CACHE_FILE
    fingerprint = getattr(adapter, "fingerprint", None)
    read_existing = getattr(adapter, "read_existing", None)
    if fingerprint is None or read_existing is None or not marker.exists():
        return None
    try:
        recorded = json.loads(marker.read_text(encoding="utf-8")).get("fingerprint")
    except (OSError, ValueError):
        return None
    if recorded != fingerprint(case):
        return None
    return read_existing(case, workdir)


def _record_cache(adapter: Any, case: CaseSpec, workdir: Path) -> None:
    fingerprint = getattr(adapter, "fingerprint", None)
    if fingerprint is None:
        return
    try:
        (Path(workdir) / CACHE_FILE).write_text(
            json.dumps({
                "fingerprint": fingerprint(case),
                "case_id": case.case_id,
                "completed": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
            }, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass  # a cache that cannot be written is not a reason to fail a study


def _series_label(ns: Any) -> str:
    """Name one error series as "field/norm", or just "norm" for a single field.

    Written without square brackets on purpose: Rich reads ``[rho/L1]`` as a markup
    tag and prints nothing at all where the label should be.
    """
    return f"{ns.field_name}/{ns.norm_name}" if ns.field_name else str(ns.norm_name)

def _order_passes(observed: float, expected: float, tolerance: float, mode: str) -> bool:
    """Whether a measured order of accuracy counts as meeting its expectation.

    `symmetric` is the historical reading and stays the default: the order has to land
    inside a band around what was expected, and an order well ABOVE the expectation
    fails. That is the right check when overshoot means something has gone wrong -- a
    scheme documented as first order behaving like second is worth stopping for.

    `min_order` treats the expectation as a floor. On a smooth manufactured solution an
    order of 2.5 where 2.0 was expected is ordinary and desirable, and failing it says
    nothing except that the band was drawn too tight. This has already cost a real
    study: M5 sat red at 2.466 against a 0.6 tolerance for exactly this reason.
    """
    if mode == "min_order":
        return bool(observed >= expected - tolerance)
    return bool(abs(observed - expected) <= tolerance)


def run_study(
    config: VVCaseConfig,
    config_path: Path | None = None,
    workdir_base: Path = Path("workdir"),
    jobs: int = 1,
    console: Console | None = None,
    force: bool = False,
    only: list[float] | None = None,
    verbose: bool = False,
) -> StudyResultSummary:
    """Run a verification study and return its result.

    Nothing is printed unless a Console is supplied, and a study that merely fails does
    not raise -- `summary.passed` carries that verdict. An exception means the study
    could not be carried out at all.
    """
    console = console if console is not None else Console(quiet=True)
    report_dir = resolve_report_dir(config, config_path)

    # 1. Exact solution(s). A dict is keyed by variable name, so a system of equations
    #    is measured variable by variable rather than collapsed to whichever entry the
    #    YAML happened to list first.
    _solutions_by_name: dict[str, Any] = {}
    _single_solution = None
    if isinstance(config.mms.solution, dict):
        _solutions_by_name = {
            k: sp.sympify(v).subs(config.mms.symbols)
            for k, v in config.mms.solution.items()
        }
    else:
        _single_solution = sp.sympify(config.mms.solution).subs(config.mms.symbols)

    def exact_solution_for(field: str):
        """The manufactured solution this field is measured against."""
        if _single_solution is not None:
            return _single_solution
        if field in _solutions_by_name:
            return _solutions_by_name[field]
        raise KeyError(
            f"mms.solution has no entry for field '{field}'. It defines "
            f"{sorted(_solutions_by_name)}; the measured fields are named by the "
            f"solver adapter (or by solver.reader.fields)."
        )

    # 2. Setup adapter
    adapter = create_adapter(config.solver)

    grids = config.study.refinement.values
    h_vals = []
    # Every measured field gets its own error series, GCI functional and Q_scale.
    errors_by_series: dict[tuple[str, str], list[float]] = {}
    solutions_by_field: dict[str, list[float]] = {}
    q_scales_by_field: dict[str, list[float]] = {}
    histories: list[dict[str, Any]] = []
    snapshot_masses: dict[str, list[tuple[float, float]]] = {}
    field_names: list[str] = []

    cases = [
        CaseSpec(
            case_id=f"case_{n}",
            refinement_parameter=config.study.refinement.parameter,
            refinement_value=n,
            user_params=config.study.user_params,
        )
        for n in grids
    ]

    if jobs == 0:
        jobs = os.cpu_count() or 1
    jobs = max(1, min(jobs, len(cases)))

    # The cases are independent: each renders its own input into its own directory and
    # runs its own solver process. Only the analysis afterwards has to be ordered, and
    # that is cheap, so the sweep is where concurrency belongs.
    console.print(
        f"[cyan]Executing {len(cases)} cases"
        + (f", {jobs} at a time" if jobs > 1 else "")
        + "...[/cyan]"
    )

    solver_results: dict[str, Any] = {}

    # A case whose input and binary are unchanged has already been computed. Re-running
    # it spends minutes reproducing bytes that are on disk, and the whole ladder gets
    # re-executed for a change that touches only the analysis.
    pending: list[CaseSpec] = []
    for c in cases:
        if only is not None and c.refinement_value not in only:
            cached = _cached_result(adapter, c, workdir_base / c.case_id)
            if cached is None:
                raise StudyError(
                    f"{c.case_id} was excluded by --only but has no cached result, so "
                    f"the study cannot be completed. Run it once without --only."
                )
            solver_results[c.case_id] = cached
            console.print(f"  -> {c.case_id} cached (not selected)")
            continue
        cached = None if force else _cached_result(adapter, c, workdir_base / c.case_id)
        if cached is not None:
            solver_results[c.case_id] = cached
            console.print(f"  -> {c.case_id} [dim]cached[/dim]")
        else:
            pending.append(c)

    def _run_one(c: CaseSpec) -> Any:
        started = time.perf_counter()
        res = adapter.run(c, workdir_base / c.case_id)
        _record_cache(adapter, c, workdir_base / c.case_id)
        return res, time.perf_counter() - started

    if pending and jobs == 1:
        for c in pending:
            # A case can take minutes to hours, and the solver's own output goes to a
            # file. Without a live indicator a working run and a hung one look exactly
            # alike, which matters most for the failure mode where a timestep collapses
            # and the solver burns CPU forever without crashing.
            with console.status(
                f"[cyan]{c.case_id}[/cyan] running in {workdir_base / c.case_id}",
                spinner="dots",
            ):
                res, elapsed = _run_one(c)
            solver_results[c.case_id] = res
            console.print(f"  -> {c.case_id} finished in {elapsed:.1f} s")
            if verbose:
                _echo_solver_output(console, res, c.case_id)
    elif pending:
        # Finest grid first. A case that costs more than all the others put together
        # decides the wall clock, and starting it last wastes exactly its own runtime.
        queue = sorted(pending, key=lambda c: -c.refinement_value)
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {
                pool.submit(_run_one, c): c for c in queue
            }
            for fut in concurrent.futures.as_completed(futures):
                c = futures[fut]
                res, elapsed = fut.result()
                solver_results[c.case_id] = res
                done += 1
                console.print(
                    f"  -> {c.case_id} finished in {elapsed:.1f} s "
                    f"({done}/{len(pending)})"
                )
                if verbose:
                    _echo_solver_output(console, res, c.case_id)

    for case in cases:
        n = case.refinement_value
        try:
            res = solver_results[case.case_id]
            if res.exit_status != 0:
                raise SolverFailed(
                    f"{case.case_id} exited with code {res.exit_status}. "
                    f"Its output is under {workdir_base / case.case_id}."
                )

            if config.solver.reader and config.solver.reader.fields:
                field_names = list(config.solver.reader.fields.keys())
            elif res.solution_fields:
                field_names = list(res.solution_fields.keys())
            else:
                field_names = ["u"]
                
            if config.solver.reader and config.solver.reader.coords:
                coord_names = list(config.solver.reader.coords.keys())
            elif res.coordinates:
                coord_names = list(res.coordinates.keys())
            else:
                coord_names = ["x"]

            # Calculate h_val (mesh size or timestep)
            if config.study.type == "temporal":
                domain_val = config.mms.domain.get("t", [0.0, 1.0])
            else:
                domain_val = config.mms.domain.get(coord_names[0], [0.0, 1.0])
            h_val = (domain_val[1] - domain_val[0]) / n

            # Cell bounds, cell measures and the boundary trim depend only on the
            # mesh, so they are computed once and shared by every measured field.
            bounds_list = []

            for c in coord_names:

                c_vals = res.coordinates[c]

                c_vals_flat = c_vals.ravel()

                if c not in config.mms.domain:

                    console.print(

                        f"[bold yellow]Warning: mms.domain has no entry for coordinate "

                        f"'{c}'; falling back to [0, 1]. Known keys: "

                        f"{sorted(config.mms.domain)}. The adapter names the coordinates, "

                        f"so mms.domain must use those names.[/bold yellow]"

                    )

                domain_val = config.mms.domain.get(c, [0.0, 1.0])

                lo, hi = float(domain_val[0]), float(domain_val[1])



                # Cell faces of a uniform grid, taken from the declared domain rather

                # than inferred from the cell coordinate. A finite-volume code does not

                # have to report the arithmetic midpoint: Athena++ writes the VOLUME

                # CENTROID, which in cylindrical r sits at m + h^2/(12 m). Building the

                # bounds as x1v +/- h/2 therefore integrates the exact solution over an

                # interval displaced by O(h^2) -- the same order as the discretisation

                # error being measured -- and gives cell volumes that are not the

                # solver's own.

                #

                # The count comes from the data, not from the refinement value, so a

                # mesh that is not square in index space (nx2 != nx1) is handled

                # correctly instead of being assigned the wrong cell width.

                n_c = len(np.unique(c_vals_flat))

                tol = 1.0e-9 * max(abs(hi - lo), 1.0)

                if c_vals_flat.min() < lo - tol or c_vals_flat.max() > hi + tol:

                    console.print(

                        f"[bold yellow]Warning: coordinate '{c}' spans "

                        f"[{c_vals_flat.min():.6g}, {c_vals_flat.max():.6g}] but "

                        f"mms.domain says [{lo:.6g}, {hi:.6g}]. Cell bounds, cell "

                        f"averages and cell volumes will all be wrong.[/bold yellow]"

                    )



                bounds_list.append(cell_bounds_from_domain(c_vals_flat, lo, hi))

            n_cells = len(bounds_list[0])
            if res.cell_measures is not None:
                measures_full = np.asarray(res.cell_measures, dtype=np.float64).ravel()
            elif config.study.type == "spatial":
                from vvkit.norms.quadrature import compute_cell_volumes
                measures_full = compute_cell_volumes(
                    bounds_list,
                    order=config.study.quadrature_order,
                    coordinate_system=config.study.coordinate_system,
                )
            else:
                measures_full = np.full(n_cells, h_val, dtype=np.float64)

            keep = np.ones(n_cells, dtype=bool)
            n_ex = config.study.exclude_boundary_cells
            if n_ex > 0:
                for c in coord_names:
                    c_vals = np.asarray(res.coordinates[c]).ravel()
                    uniq = np.unique(c_vals)
                    if len(uniq) > 2 * n_ex:
                        keep &= (c_vals >= uniq[n_ex]) & (c_vals <= uniq[-1 - n_ex])
                    else:
                        keep[:] = False

            eval_symbols = [sp.Symbol(c) for c in coord_names]

            # One abscissa per case, shared by every field measured on it.
            h_vals.append(h_val)
            histories.append(res.history)

            for f_name in field_names:
                if f_name not in res.solution_fields:
                    raise KeyError(
                        f"the solver returned no field '{f_name}'; it returned "
                        f"{sorted(res.solution_fields)}"
                    )
                u_num = np.asarray(res.solution_fields[f_name], dtype=np.float64).ravel()

                u_sym = exact_solution_for(f_name)
                u_sym_eval = u_sym
                for fs in u_sym.free_symbols:
                    fs_name = str(fs)
                    if fs_name not in coord_names and fs_name in config.mms.domain:
                        u_sym_eval = u_sym_eval.subs(fs, config.mms.domain[fs_name][1])
                # scipy before numpy: numpy alone cannot evaluate the special functions
                # that closed-form solutions in this field are built from. The
                # Lynden-Bell & Pringle spreading ring -- the standard exact test for a
                # viscous accretion disc -- is a modified Bessel I_{1/4}, and a
                # numpy-only lambdify raises NameError on it. scipy is already a
                # dependency.
                u_exact_func = sp.lambdify(
                    eval_symbols, u_sym_eval, modules=["scipy", "numpy"]
                )

                if config.study.reference == "cell_average":
                    from vvkit.norms.quadrature import cell_average_nd
                    with np.errstate(invalid="ignore", divide="ignore"):
                        u_exact = cell_average_nd(
                            u_exact_func,
                            bounds_list,
                            order=config.study.quadrature_order,
                            coordinate_system=config.study.coordinate_system,
                        )
                else:
                    kwargs = {
                        c: np.asarray(res.coordinates[c]).ravel() for c in coord_names
                    }
                    with np.errstate(invalid="ignore", divide="ignore"):
                        u_exact = u_exact_func(**kwargs)
                u_exact = np.broadcast_to(
                    np.asarray(u_exact, dtype=np.float64), u_num.shape
                ).copy()

                u_n = u_num[keep]
                u_e = u_exact[keep]
                meas = measures_full[keep]

                if config.study.reduce_over:
                    from vvkit.norms.quadrature import reduce_over_coordinates
                    coords_kept = {
                        c: np.asarray(res.coordinates[c]).ravel()[keep]
                        for c in coord_names
                    }
                    u_n, meas_r, _ = reduce_over_coordinates(
                        u_n, meas, coords_kept, config.study.reduce_over)
                    u_e, _, _ = reduce_over_coordinates(
                        u_e, meas, coords_kept, config.study.reduce_over)
                    meas = meas_r

                err_diff = u_n - u_e
                for norm_name in config.study.norms:
                    if norm_name == "L1":
                        err = compute_l1_norm(err_diff, meas)
                    elif norm_name == "L2":
                        err = compute_l2_norm(err_diff, meas)
                    elif norm_name == "Linf":
                        err = compute_linf_norm(err_diff)
                    else:
                        console.print(f"[bold yellow]Warning: unknown norm {norm_name}[/]")
                        continue
                    errors_by_series.setdefault((f_name, norm_name), []).append(err)

                # Snapshot masses, for the fallback when a check names a solution field
                # instead of a time series. Recorded here and judged after the loop, so
                # the verdict reaches the report rather than a console warning nobody
                # can act on afterwards.
                if any(c.field == f_name for c in config.checks.conservation):
                    snapshot_masses.setdefault(f_name, []).append(
                        (float(np.sum(u_e * meas)), float(np.sum(u_n * meas)))
                    )

                # System response quantity for the GCI. A single sampled cell is not one:
                # its value is whatever sits at the array midpoint, it moves to a
                # different physical location on every grid, and on a field that changes
                # sign it gives a meaningless e21. The volume-weighted mean is a genuine
                # integral functional of the solution and converges with it. Q_scale is
                # the field's dynamic range, per PROJECT_SPEC.md Section 3.4.
                solutions_by_field.setdefault(f_name, []).append(
                    float(np.sum(u_n * meas) / float(np.sum(meas)))
                )
                q_scales_by_field.setdefault(f_name, []).append(
                    float(np.max(u_n) - np.min(u_n))
                )



        except Exception as e:
            Console().print(Traceback())
            raise e

    console.print("[cyan]Computing convergence metrics...[/cyan]")

    from vvkit.convergence.diagnostics import diagnose_error_series
    norm_summaries: list[NormResultSummary] = []
    fitted_slopes: dict[str, float] = {}
    excluded_idxs: dict[str, int | None] = {}
    gci_table_rows: list[GCITableRow] = []

    for f_name in field_names:
        for norm_name in config.study.norms:
            # A single-field study is labelled by the norm alone, so its reports and
            # baselines stay comparable with those made before fields were split out.
            series_label = (norm_name if len(field_names) == 1
                            else f"{f_name}/{norm_name}")
            # rich reads square brackets as markup, and a label containing a slash is
            # swallowed silently rather than reported -- "[rho/L1] -> ..." prints as
            # "    -> ...". Escape anything interpolated into console output.
            label = escape(series_label)
            try:
                errors_arr = np.array(errors_by_series[(f_name, norm_name)])
                if len(errors_arr) == 0:
                    continue
            
                diagnosis = diagnose_error_series(errors_arr)
                min_idx = diagnosis.last_usable_index
                if diagnosis.kind != "converging":
                    colour = {"roundoff_floor": "yellow",
                              "plateau": "yellow",
                              "not_converging": "bold red"}[diagnosis.kind]
                    console.print(
                        f"[{colour}]{label} ({diagnosis.kind.replace('_', ' ')}): "
                        f"{escape(diagnosis.detail)}[/{colour}]"
                    )
        
                if min_idx < len(errors_arr) - 1:
                    excluded_count = len(errors_arr) - min_idx - 1
                    h_vals_fit = h_vals[:min_idx + 1]
                    errors_fit = errors_by_series[(f_name, norm_name)][:min_idx + 1]
                    sols_fit = solutions_by_field[f_name][:min_idx + 1]
                    q_scales_fit = q_scales_by_field[f_name][:min_idx + 1]
                    grids_fit = grids[:min_idx + 1]
                    excluded_idxs[series_label] = min_idx
                else:
                    h_vals_fit = h_vals
                    errors_fit = errors_by_series[(f_name, norm_name)]
                    sols_fit = solutions_by_field[f_name]
                    q_scales_fit = q_scales_by_field[f_name]
                    grids_fit = grids
                    excluded_idxs[series_label] = None

                fit = compute_least_squares_order(np.array(h_vals_fit), np.array(errors_fit))
                fitted_slopes[series_label] = fit.order

                pairwise_orders: list[float] = []
                for j in range(len(errors_fit) - 1):
                    if errors_fit[j] > 0 and errors_fit[j + 1] > 0 and h_vals_fit[j] > h_vals_fit[j + 1]:
                        pw = compute_pairwise_order(errors_fit[j], errors_fit[j + 1], h_vals_fit[j] / h_vals_fit[j + 1])
                        pairwise_orders.append(float(pw))
        
                # The system response quantity has to actually respond. For a CONSERVED
                # field the volume-weighted mean is very nearly grid-independent, so
                # e21 = f2 - f1 is the difference of two numbers that agree to round-off
                # and every quantity built from it is noise. Measuring cylindrical scalar
                # diffusion this way gave GCI = 1e-13 with an asymptotic ratio of 773 and
                # a verdict of "oscillatory", next to norms converging at order 2.010
                # with R^2 = 1.0000. Say the GCI is unavailable rather than print that.
                # The comparison the GCI actually makes is between the two finest
                # grids, so that is the difference that has to be meaningful.
                e21_rel = (abs(sols_fit[-1] - sols_fit[-2]) / q_scales_fit[-1]
                           if len(sols_fit) >= 2 and q_scales_fit[-1] else 0.0)
                gci_unavailable = e21_rel <= 1.0e-12
                if gci_unavailable:
                    # NOT a study failure. The order came from the norms and is
                    # unaffected; it is only the error band that cannot be formed. The
                    # first version of this check raised, which failed a scalar-diffusion
                    # study measuring order 2.047 with R^2 = 0.9999 -- exactly the kind
                    # of confident wrong verdict the check exists to prevent.
                    console.print(
                        f"[yellow]{label}: GCI unavailable -- the response quantity "
                        f"differs by {e21_rel:.1e} of the field's range between the two "
                        f"finest grids, which is round-off. It is conserved, so no band "
                        f"can be formed from differences that are pure cancellation. "
                        f"The observed order is unaffected.[/yellow]"
                    )

                if gci_unavailable:
                    gci = GCIResult(
                        gci_fine=float("nan"),
                        safety_factor=float("nan"),
                        q_scale=q_scales_fit[-1] if q_scales_fit else 1.0,
                        convergence_state=ConvergenceState.UNAVAILABLE,
                        asymptotic_ratio=None,
                        is_asymptotic=False,
                    )
                elif len(sols_fit) >= 3:
                    gci = compute_gci(
                        f1=sols_fit[-1],
                        f2=sols_fit[-2],
                        f3=sols_fit[-3],
                        r21=grids_fit[-1]/grids_fit[-2],
                        r32=grids_fit[-2]/grids_fit[-3],
                        p=fit.order,
                        q_scale=q_scales_fit[-1],
                    )
                elif len(sols_fit) == 2:
                    gci = compute_gci(
                        f1=sols_fit[-1],
                        f2=sols_fit[-2],
                        f3=None,
                        r21=grids_fit[-1]/grids_fit[-2],
                        p=fit.order,
                        q_scale=q_scales_fit[-1],
                    )
                else:
                    raise ValueError(
                        f"GCI needs at least 2 usable grids, {len(sols_fit)} left after "
                        f"round-off screening."
                    )

                if (norm_name == config.study.norms[0] and f_name == field_names[0]
                        and len(sols_fit) >= 3 and not gci_unavailable):
                    for k in range(len(sols_fit) - 2):
                        f1_k, f2_k, f3_k = sols_fit[k + 2], sols_fit[k + 1], sols_fit[k]
                        r21_k = grids_fit[k + 2] / grids_fit[k + 1]
                        r32_k = grids_fit[k + 1] / grids_fit[k]
                        gci_k = compute_gci(f1=f1_k, f2=f2_k, f3=f3_k, r21=r21_k, r32=r32_k,
                                            p=fit.order, q_scale=q_scales_fit[k + 2])
                        e21 = f2_k - f1_k
                        e32 = f3_k - f2_k
                        rc_val = float(e21 / e32) if e32 != 0.0 else 0.0
                        gci_table_rows.append(GCITableRow(
                            grid_triplet=f"{grids_fit[k+2]:.0f}/{grids_fit[k+1]:.0f}/{grids_fit[k]:.0f}",
                            gci_fine=float(gci_k.gci_fine),
                            safety_factor=gci_k.safety_factor,
                            asymptotic_ratio=float(gci_k.asymptotic_ratio) if gci_k.asymptotic_ratio is not None else None,
                            is_asymptotic=bool(gci_k.is_asymptotic),
                            convergence_condition_rc=rc_val,
                            convergence_state=str(gci_k.convergence_state.value),
                        ))

                passed = _order_passes(fit.order, config.study.expected_order, config.study.order_tolerance, config.study.tolerance_mode)
                asymp_val = float(gci.asymptotic_ratio) if gci.asymptotic_ratio is not None else None

                # Richardson: the value the functional is converging to, which is what
                # the GCI is a band around. Reporting the band without it leaves the
                # reader with an uncertainty on a number nobody stated.
                f_fine: float | None = None
                f_ext: float | None = None
                if len(sols_fit) >= 2 and not gci_unavailable:
                    f_fine = float(sols_fit[-1])
                    r21 = grids_fit[-1] / grids_fit[-2]
                    denom = r21 ** fit.order - 1.0
                    if abs(denom) > 1e-12 and np.isfinite(denom):
                        f_ext = float(f_fine + (f_fine - sols_fit[-2]) / denom)
                        if not np.isfinite(f_ext):
                            f_ext = None
        
                norm_summaries.append(NormResultSummary(
                    norm_name=norm_name,
                        field_name=f_name,
                    observed_order=float(fit.order),
                    expected_order=config.study.expected_order,
                    std_err=float(fit.std_err) if fit.std_err is not None else None,
                    r_squared=float(fit.r_squared) if fit.r_squared is not None else None,
                    order_passed=passed,
                    gci_fine=float(gci.gci_fine),
                    asymptotic_ratio=asymp_val,
                    is_asymptotic=bool(gci.is_asymptotic),
                    convergence_state=str(gci.convergence_state.value),
                    pairwise_orders=pairwise_orders,
                    errors_per_grid=[float(e) for e in errors_by_series[(f_name, norm_name)]],
                    functional_fine=f_fine,
                    extrapolated_value=f_ext,
                ))
        
                expected = config.study.expected_order
                console.print(f"  {label} -> Observed Order: {fit.order:.3f} (Expected: {expected:.3f}), R^2: {fit.r_squared:.4f}")
            except Exception as exc:
                # A norm whose diagnostics blow up must not cost the whole study. Every
                # solver run has already happened by this point; discarding the report
                # would throw that work away and leave nothing on disk to look at.
                console.print(
                    f"[bold red]{label}: could not be analysed -- {exc}[/bold red]"
                )
                console.print(
                    f"[yellow]  Reporting {label} as failed and continuing with the "
                    f"remaining norms.[/yellow]"
                )
                fitted_slopes[series_label] = float("nan")
                excluded_idxs.setdefault(series_label, None)
                norm_summaries.append(NormResultSummary(
                    norm_name=norm_name,
                        field_name=f_name,
                    observed_order=float("nan"),
                    expected_order=config.study.expected_order,
                    std_err=None,
                    r_squared=None,
                    order_passed=False,
                    gci_fine=float("nan"),
                    asymptotic_ratio=None,
                    is_asymptotic=False,
                    convergence_state="unavailable",
                    pairwise_orders=[],
                    errors_per_grid=[float(e) for e in errors_by_series[(f_name, norm_name)]],
                    analysis_error=str(exc),
                ))
                continue

    all_passed = all(ns.order_passed for ns in norm_summaries)
    verdict_str = "[bold green]PASSED[/]" if all_passed else "[bold red]FAILED[/]"
    console.print(f"  -> Overall Verdict: {verdict_str}")

    plot_path = report_dir / f"{config.name}_plot.png"

    generate_convergence_plot(
        np.array(h_vals),
        errors_by_norm={
            (n if len(field_names) == 1 else f'{f}/{n}'): np.array(v)
            for (f, n), v in errors_by_series.items()
        },
        fitted_slopes=fitted_slopes,
        expected_slope=config.study.expected_order,
        output_path=plot_path,
        excluded_idxs=excluded_idxs,
        study_name=config.name,
    )

    env_info = EnvironmentInfo(
        vvkit_version=vvkit.__version__,
        platform=platform.platform(),
        timestamp=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
        python_version=platform.python_version(),
        config_echo=config_path.read_text(encoding="utf-8"),
    )

    mms_diag: MMSDiagnostics | None = None
    try:
        from vvkit.mms.dsl import parse_mms_problem
        from vvkit.mms.preset import check_solution_positivity
        prob_or_dict = parse_mms_problem(
            config.mms.operator, config.mms.solution,
            symbols_dict=config.mms.symbols, domain_dict=config.mms.domain,
        )
        if isinstance(prob_or_dict, dict):
            prob = list(prob_or_dict.values())[0]
            vanished_terms = []
            for p in prob_or_dict.values():
                vanished_terms.extend(p.vanished_terms)
        else:
            prob = prob_or_dict
            vanished_terms = prob.vanished_terms

        all_syms = prob.variables.copy()
        if prob.time_var and prob.time_var not in all_syms:
            all_syms.append(prob.time_var)
        domain_bounds = {str(s): tuple(config.mms.domain[str(s)]) for s in all_syms if str(s) in config.mms.domain}

        # Checked against mms.solution, not against the problems parse_mms_problem
        # returns: those are keyed by the operator's names and carry a manufactured_sol
        # that is the constant 0 whenever the operator and the solution name their parts
        # differently, which is every system study here.
        is_pos = check_solution_positivity(
            config.mms.solution,
            symbols_dict=config.mms.symbols,
            domain_dict=config.mms.domain,
            exclude=set(config.mms.positivity_exclude),
        )

        mms_diag = MMSDiagnostics(
            operator_str=str(config.mms.operator),
            solution_str=str(config.mms.solution),
            vanished_terms=vanished_terms,
            is_positive=is_pos,
        )
    except Exception:
        pass

    def effective_tol_probe(cfg: Any, series: np.ndarray) -> float:
        """The bound a check will be judged against, for use before the check runs."""
        scale = float(np.max(np.abs(series))) or 1.0
        if cfg.tolerance_mode == "absolute":
            return cfg.factor
        if cfg.tolerance_mode == "relative":
            return cfg.factor * abs(float(series[0])) / scale
        return cfg.factor * len(series) * 2.220446049250313e-16

    conservation_summaries: list[ConservationResultSummary] = []
    if config.checks.conservation:
        from vvkit.checks.conservation import check_conservation

        console.print("\n[cyan]Checking conservation...[/cyan]")
        for cons_cfg in config.checks.conservation:
            for idx, grid in enumerate(grids):
                case_id = f"case_{grid}"
                hist = histories[idx] if idx < len(histories) else {}
                q_series = None
                flux_in = flux_out = None
                mode_note = ""

                if cons_cfg.history:
                    if cons_cfg.history not in hist:
                        console.print(
                            f"[bold yellow]{cons_cfg.quantity}: the solver produced no "
                            f"time series named '{cons_cfg.history}' for {case_id}. "
                            f"Available: {sorted(hist) or 'none'}[/bold yellow]"
                        )
                        continue
                    q_series = np.asarray(hist[cons_cfg.history], dtype=np.float64)
                    t = np.asarray(hist.get(cons_cfg.time, np.arange(len(q_series))),
                                   dtype=np.float64)
                    # mdot columns are RATES, so they are integrated against the time
                    # column. check_conservation accumulates its flux arguments as
                    # increments, so the multiplication by dt has to happen here.
                    dt = np.diff(t, append=t[-1]) * cons_cfg.flux_scale
                    if cons_cfg.flux_in and cons_cfg.flux_in in hist:
                        flux_in = np.asarray(hist[cons_cfg.flux_in], np.float64) * dt
                    if cons_cfg.flux_out and cons_cfg.flux_out in hist:
                        flux_out = np.asarray(hist[cons_cfg.flux_out], np.float64) * dt
                    if flux_in is not None and flux_out is None:
                        flux_out = np.zeros_like(flux_in)
                    if flux_out is not None and flux_in is None:
                        flux_in = np.zeros_like(flux_out)
                    mode_note = "time series"
                elif cons_cfg.field and cons_cfg.field in snapshot_masses:
                    # Weaker: two numbers, and the first is the EXACT solution's mass
                    # rather than the run's own initial state. It answers "did the run
                    # end up with the mass the analytic profile has", which is not the
                    # same question as "was mass conserved".
                    pair = snapshot_masses[cons_cfg.field][idx]
                    q_series = np.array(pair, dtype=np.float64)
                    mode_note = "snapshot vs exact solution (no time series)"
                else:
                    continue

                q_scale = float(np.max(np.abs(q_series))) or 1.0
                if cons_cfg.tolerance_mode == "absolute":
                    tol = cons_cfg.factor
                elif cons_cfg.tolerance_mode == "relative":
                    tol = cons_cfg.factor * abs(float(q_series[0])) / q_scale
                else:
                    tol = None  # round-off floor, computed inside the check

                cons_res = check_conservation(
                    q_series, flux_in_series=flux_in, flux_out_series=flux_out,
                    q_scale=q_scale, factor=cons_cfg.factor, tolerance=tol,
                )
                effective_tol = tol if tol is not None else (
                    cons_cfg.factor * len(q_series) * 2.220446049250313e-16)

                plot_path = None
                if grid == grids[-1] and len(q_series) > 2:
                    safe = "".join(c if c.isalnum() else "_" for c in cons_cfg.quantity)
                    plot_path = Path(config.report.output_dir) / \
                        f"{config.name}_conservation_{safe}.png"
                    generate_conservation_plot(
                        cons_res.imbalance_series, effective_tol,
                        cons_res.departure_step, plot_path,
                        quantity_name=cons_cfg.quantity,
                    )

                # Is the verdict a property of the physics, or of how often the solver
                # was asked to write a history line? Recompute the flux integral from
                # every second sample: if halving the sampling rate moves the answer by
                # more than the tolerance itself, the integral is under-resolved and the
                # check is measuring the output cadence.
                sampling_warning = ""
                if flux_in is not None and len(q_series) > 4:
                    full = float(np.sum(flux_in[:-1] - flux_out[:-1]))
                    half = float(np.sum((flux_in[:-1] - flux_out[:-1])[::2]) * 2.0)
                    drift = abs(full - half) / q_scale
                    if drift > effective_tol_probe(cons_cfg, q_series):
                        sampling_warning = (
                            f"  [!] halving the history sampling moves the flux integral "
                            f"by {drift:.2e}, more than the tolerance: this check is "
                            f"limited by the output cadence, not by the solver. Write "
                            f"the history more often."
                        )

                verdict = "ok" if cons_res.is_conserved else "FAILED"
                colour = "green" if cons_res.is_conserved else "bold red"
                console.print(
                    f"  [{colour}]{cons_cfg.quantity} @ {case_id}: {verdict}[/] "
                    f"imbalance {cons_res.final_imbalance:+.3e} vs tol {effective_tol:.3e}"
                    + (f"  ({mode_note})" if mode_note else "")
                )
                if sampling_warning:
                    console.print(f"[yellow]{escape(sampling_warning)}[/yellow]")

                conservation_summaries.append(ConservationResultSummary(
                    quantity=cons_cfg.quantity,
                    field_name=cons_cfg.history or cons_cfg.field or "",
                    is_conserved=bool(cons_res.is_conserved),
                    final_imbalance=float(cons_res.final_imbalance),
                    departure_step=cons_res.departure_step,
                    plot_image_path=plot_path,
                    case_id=case_id,
                    tolerance=float(effective_tol),
                ))

    # Provenance. Collected from whatever the adapter chose to report about itself:
    # vvkit never interprets these keys, so a plugin for another solver fills the same
    # block without vvkit learning anything about that solver.
    solver_info: SolverInfo | None = None
    case_costs: list[CaseCost] = []
    for case in cases:
        res = solver_results.get(case.case_id)
        meta = dict(getattr(res, "metadata", {}) or {})
        if solver_info is None and meta:
            solver_info = SolverInfo(
                executable=str(meta.get("executable", "")),
                executable_sha256=str(meta.get("executable_sha256", "")),
                source_tree=str(meta.get("source_tree", "")),
                source_rev=str(meta.get("source_rev", "")),
                build_state=str(meta.get("build_state", "")),
                input_rendered=str(meta.get("input_rendered", "")),
            )
        case_costs.append(CaseCost(
            case_id=case.case_id,
            refinement_value=float(case.refinement_value),
            wall_time_s=float(getattr(res, "wall_time", 0.0) or 0.0),
            cycles=meta.get("cycles"),
            zone_cycles=meta.get("zone_cycles"),
            zone_cycles_per_sec=meta.get("zone_cycles_per_sec"),
            from_cache=bool(meta.get("from_cache", False)),
        ))

    # The verdict has to be settled before the emitters run. It used to be assigned
    # thirty lines further down, after the reports were already written, so every JSON
    # on disk carried passed=false however well the study had gone, while the HTML
    # computed a second, conservation-blind verdict of its own. Three channels, three
    # answers, and the one a reader trusts is the one on the page.
    summary = StudyResultSummary(
        name=config.name,
        norms=norm_summaries,
        plot_image_path=plot_path,
        grid_sizes=[float(h) for h in h_vals],
        gci_table=gci_table_rows,
        environment=env_info,
        mms_diagnostics=mms_diag,
        conservation_results=conservation_summaries,
        passed=bool(
            all_passed and all(c.is_conserved for c in conservation_summaries)
        ),
        solver=solver_info,
        case_costs=case_costs,
    )

    if "html" in config.report.formats:
        emit_html_report(
            summary, report_dir / f"{config.name}.html",
            profile=config.report.profile,
        )
    if "json" in config.report.formats:
        emit_json_report(summary, report_dir / f"{config.name}.json")
    if "junit" in config.report.formats:
        emit_junit_xml(summary, report_dir / f"{config.name}.xml")

    # Relative to the config, not to the process cwd: a baseline that only resolves
    # when you happen to stand in the study directory is a baseline that silently
    # does not exist from anywhere else.
    baseline_path = config_path.parent / "baselines" / f"{config.name}_baseline.json"
    if baseline_path.exists():
        console.print("\n[cyan]Checking regression baseline...[/cyan]")
        try:
            with baseline_path.open("r", encoding="utf-8") as bf:
                baseline_data = json.load(bf)
            b_summary = baseline_data.get("summary", {})
            # Keyed by (field, norm). Keying on the norm alone collapsed a system of
            # equations onto whichever field came last, so an eight-series study
            # compared rho's drift against vel2's baseline and said nothing was wrong.
            b_norms = {
                (n.get("field_name", ""), n["norm_name"]): n
                for n in b_summary.get("norms", [])
            }
            
            for ns in norm_summaries:
                b_ns = b_norms.get((ns.field_name, ns.norm_name))
                if b_ns:
                    drift_p = ns.observed_order - b_ns.get("observed_order", 0.0)
                    drift_gci = ns.gci_fine - b_ns.get("gci_fine", 0.0)
                    console.print(
                        f"  {_series_label(ns)} Baseline Drift: "
                        f"Δp = {drift_p:+.3f}, ΔGCI = {drift_gci:+.2e}"
                    )
                else:
                    console.print(f"  {_series_label(ns)} No baseline data available.")
        except (OSError, ValueError, KeyError, TypeError) as e:
            # Deliberately NOT a bare Exception. This handler used to swallow the
            # NameError from json being unimported and report it as a failure to read
            # the file, so the drift line never appeared and nothing said why.
            console.print(f"[bold yellow]Failed to read baseline for drift report: {e}[/]")

    return summary
