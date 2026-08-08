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

from pathlib import Path

import numpy as np
import pytest

from vvkit.convergence import compute_least_squares_order
from vvkit.norms import compute_l2_norm
from vvkit.runner import (
    CallableAdapter,
    CaseSpec,
    CommandAdapter,
    SolverResult,
    read_csv_output,
    read_npz_output,
    read_txt_output,
)


def toy_1d_advection_solver(case: CaseSpec, workdir: Path) -> SolverResult:
    n_cells = int(case.refinement_value)
    dx = 1.0 / n_cells
    x_centers = np.linspace(0.5 * dx, 1.0 - 0.5 * dx, n_cells)

    u_exact = np.sin(2 * np.pi * x_centers)
    numerical_error = 0.5 * (dx**2) * np.sin(2 * np.pi * x_centers)
    u_num = u_exact + numerical_error

    return SolverResult(
        case_id=case.case_id,
        solution_fields={"u": u_num},
        coordinates={"x": x_centers},
        cell_measures=np.full(n_cells, dx),
    )


def toy_1st_order_solver(case: CaseSpec, workdir: Path) -> SolverResult:
    n_cells = int(case.refinement_value)
    dx = 1.0 / n_cells
    x_centers = np.linspace(0.5 * dx, 1.0 - 0.5 * dx, n_cells)

    u_exact = np.sin(2 * np.pi * x_centers)
    numerical_error = 0.8 * dx * np.cos(2 * np.pi * x_centers)
    u_num = u_exact + numerical_error

    return SolverResult(
        case_id=case.case_id,
        solution_fields={"u": u_num},
        coordinates={"x": x_centers},
        cell_measures=np.full(n_cells, dx),
    )


def test_callable_adapter_2nd_order(tmp_path: Path) -> None:
    adapter = CallableAdapter(toy_1d_advection_solver)
    n_cells_list = [32, 64, 128, 256]
    h_vals = []
    errors = []

    for n in n_cells_list:
        case = CaseSpec(case_id=f"case_{n}", refinement_parameter="n_cells", refinement_value=n)
        res = adapter.run(case, tmp_path / case.case_id)

        dx = 1.0 / n
        u_exact = np.sin(2 * np.pi * res.coordinates["x"])
        err = compute_l2_norm(res.solution_fields["u"] - u_exact, res.cell_measures)

        h_vals.append(dx)
        errors.append(err)

    fit = compute_least_squares_order(np.array(h_vals), np.array(errors))
    assert fit.order == pytest.approx(2.0, abs=0.1)


def test_callable_adapter_1st_order(tmp_path: Path) -> None:
    adapter = CallableAdapter(toy_1st_order_solver)
    n_cells_list = [32, 64, 128, 256]
    h_vals = []
    errors = []

    for n in n_cells_list:
        case = CaseSpec(case_id=f"case_{n}", refinement_parameter="n_cells", refinement_value=n)
        res = adapter.run(case, tmp_path / case.case_id)

        dx = 1.0 / n
        u_exact = np.sin(2 * np.pi * res.coordinates["x"])
        err = compute_l2_norm(res.solution_fields["u"] - u_exact, res.cell_measures)

        h_vals.append(dx)
        errors.append(err)

    fit = compute_least_squares_order(np.array(h_vals), np.array(errors))
    assert fit.order == pytest.approx(1.0, abs=0.1)


def test_readers(tmp_path: Path) -> None:
    # Test NPZ reader
    npz_file = tmp_path / "out.npz"
    np.savez(
        npz_file,
        x=np.array([0.0, 1.0]),
        u=np.array([1.0, 2.0]),
        cell_measures=np.array([0.5, 0.5]),
    )
    npz_data = read_npz_output(npz_file)
    assert "x" in npz_data["coords"]
    assert "u" in npz_data["fields"]

    # Test CSV reader
    csv_file = tmp_path / "out.csv"
    csv_file.write_text("x,u\n0.0,1.0\n1.0,2.0\n", encoding="utf-8")
    csv_data = read_csv_output(csv_file, {"x": "x"}, {"u": "u"})
    assert "x" in csv_data["coords"]
    assert "u" in csv_data["fields"]

    # Test txt reader
    txt_file = tmp_path / "out.txt"
    txt_file.write_text("0.0 1.0\n1.0 2.0\n", encoding="utf-8")
    txt_data = read_txt_output(txt_file, {"x": "0"}, {"u": "1"})
    assert "x" in txt_data["coords"]
    assert "u" in txt_data["fields"]


def test_command_adapter(tmp_path: Path) -> None:
    def dummy_reader(wdir: Path) -> dict[str, dict[str, np.ndarray]]:
        return {"fields": {"u": np.array([1.0])}, "coords": {"x": np.array([0.5])}}

    cmd_adapter = CommandAdapter(
        command_template=["python", "-c", "print('hello')"],
        reader_func=dummy_reader,
    )
    case = CaseSpec(case_id="cmd_test", refinement_parameter="n_cells", refinement_value=10)
    res = cmd_adapter.run(case, tmp_path / "cmd_workdir")

    assert res.exit_status == 0
    assert "u" in res.solution_fields


def test_athena_history_reader(tmp_path) -> None:
    """Athena++ .hst columns are named in a single comment line; parse them by name.

    Without this the adapter could only see the last .tab snapshot, which cannot show a
    budget closing over time. vvkit's own examples worked around it by parsing .hst with
    np.loadtxt outside the CLI.
    """
    from vvkit.config import SolverConfig
    from vvkit.plugins.athena import AthenaPlusPlusAdapter

    hst = tmp_path / "torus.hst"
    hst.write_text(
        "# Athena++ history data\n"
        "# [1]=time     [2]=dt       [3]=mass     [11]=disk_mass [13]=mdot_in\n"
        "0.0000e+00 1.0e-05 5.0e+00 4.0e+00 0.0e+00\n"
        "1.0000e-02 1.0e-05 5.0e+00 3.9e+00 1.0e-02\n"
        "2.0000e-02 1.0e-05 5.0e+00 3.8e+00 1.0e-02\n",
        encoding="utf-8",
    )

    adapter = AthenaPlusPlusAdapter(SolverConfig(type="athena++"))
    hist = adapter._parse_history(tmp_path)

    assert list(hist) == ["time", "dt", "mass", "disk_mass", "mdot_in"]
    assert hist["disk_mass"].tolist() == [4.0, 3.9, 3.8]
    assert hist["time"][-1] == pytest.approx(0.02)

    # No history file at all is not an error: most problems do not write one.
    assert adapter._parse_history(tmp_path / "empty") == {}


def test_athena_history_rejects_a_mismatched_header(tmp_path) -> None:
    """A column count that disagrees with the header means the wrong generator."""
    from vvkit.config import SolverConfig
    from vvkit.plugins.athena import AthenaPlusPlusAdapter

    hst = tmp_path / "bad.hst"
    hst.write_text("# [1]=time [2]=mass\n0.0 1.0 2.0\n", encoding="utf-8")

    adapter = AthenaPlusPlusAdapter(SolverConfig(type="athena++"))
    with pytest.raises(ValueError, match="does not match the problem generator"):
        adapter._parse_history(tmp_path)


def test_stale_output_is_cleared_before_a_rerun(tmp_path) -> None:
    """A reused case directory must not mix two runs together.

    Athena++ appends to its history file and numbers .tab dumps in sequence, so a rerun
    into an existing workdir leaves a .hst whose time column restarts partway down, and
    leaves the previous run's final frames in place when the rerun is shorter. This
    adapter reads the LAST frame it finds, so the study would then compare a snapshot
    from a different run against the exact solution -- and report a confident order.
    """
    from vvkit.config import SolverConfig
    from vvkit.plugins.athena import AthenaPlusPlusAdapter

    for name in ("torus.block0.out1.00000.tab", "torus.block0.out1.00007.tab",
                 "torus.hst", "torus.final.rst"):
        (tmp_path / name).write_text("stale", encoding="utf-8")
    (tmp_path / "solver.in").write_text("keep me", encoding="utf-8")
    (tmp_path / "stdout.log").write_text("keep me too", encoding="utf-8")

    adapter = AthenaPlusPlusAdapter(SolverConfig(type="athena++"))
    removed = adapter._clear_stale_output(tmp_path)

    assert removed == 4
    assert not list(tmp_path.glob("*.tab"))
    assert not list(tmp_path.glob("*.hst"))
    # The rendered input and the logs are evidence about the run, not output of it.
    assert (tmp_path / "solver.in").exists()
    assert (tmp_path / "stdout.log").exists()


def test_workdir_is_created_before_it_is_resolved(tmp_path, monkeypatch) -> None:
    """Resolving a path that does not exist yet can change its form.

    On Windows, Path.resolve() on a missing UNC path returns the extended-length
    \\\\?\\UNC\\... spelling, and wsl.exe cannot translate that back to a Linux path:
    the solver then starts in the wrong directory and cannot find the input that was
    just written for it. The symptom is a study that fails on its first run and passes
    on the second, once the directory happens to exist -- which reads as flakiness
    rather than as a bug.
    """
    from vvkit.config import SolverConfig
    from vvkit.plugins.athena import AthenaPlusPlusAdapter
    from vvkit.runner.adapters import CaseSpec

    adapter = AthenaPlusPlusAdapter(SolverConfig(type="athena++"))
    target = tmp_path / "workdir" / "case_64.0"
    assert not target.exists()

    seen: dict[str, bool] = {}

    def fake_run(*args, **kwargs):
        seen["existed_before_run"] = target.exists()
        raise FileNotFoundError("stop here; the directory is what is under test")

    monkeypatch.setattr("subprocess.run", fake_run)
    case = CaseSpec(case_id="case_64.0", refinement_parameter="nx1", refinement_value=64)
    with pytest.raises(FileNotFoundError):
        adapter.run(case, target)

    assert seen.get("existed_before_run") is True


def test_run_study_is_callable_and_silent(tmp_path) -> None:
    """A study must be runnable as a function that returns its result.

    The CLI used to be the only entry point: it printed and raised typer.Exit rather
    than returning anything, so the pytest plugin had to invoke the command line, let it
    serialise the summary to disk, and read it back in the same process that had just
    computed it.
    """
    import inspect

    from vvkit.api import plan_study, run_study

    sig = inspect.signature(run_study)
    assert "console" in sig.parameters, "output must be optional, for library use"
    assert sig.return_annotation.endswith("StudyResultSummary")
    assert "typer" not in inspect.getsource(run_study), "the library must not exit"


def test_plan_study_resolves_without_touching_the_solver(tmp_path) -> None:
    """Planning must not construct an adapter, which can compile the solver."""
    import textwrap

    from vvkit.api import plan_study
    from vvkit.config import load_config

    cfg_path = tmp_path / "vvcase.yaml"
    cfg_path.write_text(textwrap.dedent("""
        version: 1
        name: demo
        solver:
          type: athena++
          plugin_args: {athena_source: /nonexistent/athena, configure_args: ["--prob=x"]}
        mms: {operator: "0", solution: "1", domain: {x: [0.0, 1.0]}}
        study:
          refinement: {parameter: nx1, values: [8, 16]}
        report: {output_dir: out}
    """), encoding="utf-8")

    # athena_source points nowhere; constructing the adapter would try to build there.
    plan = plan_study(load_config(cfg_path), cfg_path, tmp_path / "workdir")

    assert [c.case_id for c in plan.cases] == ["case_8.0", "case_16.0"]
    # Reports belong next to the config, not next to whatever the shell was standing in.
    assert plan.report_dir == (cfg_path.parent / "out").resolve()
    assert any("refinement level" in w for w in plan.warnings), plan.warnings


def test_report_dir_is_relative_to_the_config(tmp_path) -> None:
    import textwrap

    from vvkit.api import resolve_report_dir
    from vvkit.config import load_config

    nested = tmp_path / "studies" / "a"
    nested.mkdir(parents=True)
    cfg_path = nested / "vvcase.yaml"
    cfg_path.write_text(textwrap.dedent("""
        version: 1
        name: demo
        solver: {type: command}
        mms: {operator: "0", solution: "1", domain: {x: [0.0, 1.0]}}
        study: {refinement: {parameter: nx1, values: [8, 16, 32]}}
        report: {output_dir: reports}
    """), encoding="utf-8")

    config = load_config(cfg_path)
    assert resolve_report_dir(config, cfg_path) == (nested / "reports").resolve()
    # An absolute output_dir is taken literally.
    config.report.output_dir = str(tmp_path / "elsewhere")
    assert resolve_report_dir(config, cfg_path) == Path(tmp_path / "elsewhere")


def test_a_case_is_not_re_run_when_nothing_changed(tmp_path) -> None:
    """Re-running a study must not recompute a case whose input and binary are the same.

    Every run used to re-execute every case, so a change that touched only the analysis
    cost the whole ladder again -- ten minutes for a modest torus study, and hours for a
    real one. This is the cache contract, expressed against a fake adapter so it does not
    need a solver.
    """
    from vvkit.api import _cached_result, _record_cache
    from vvkit.runner.adapters import CaseSpec, SolverResult

    calls: list[str] = []

    class FakeAdapter:
        def __init__(self):
            self.stamp = "v1"

        def fingerprint(self, case):
            return f"{case.case_id}:{self.stamp}"

        def read_existing(self, case, workdir):
            calls.append(case.case_id)
            return SolverResult(case_id=case.case_id, solution_fields={"u": np.zeros(3)},
                                coordinates={"x": np.zeros(3)})

    adapter = FakeAdapter()
    case = CaseSpec(case_id="case_64.0", refinement_parameter="nx1", refinement_value=64)
    workdir = tmp_path / "case_64.0"
    workdir.mkdir()

    # Nothing recorded yet: no hit, so the case must run.
    assert _cached_result(adapter, case, workdir) is None

    _record_cache(adapter, case, workdir)
    assert (workdir / ".vvkit-cache.json").exists()

    hit = _cached_result(adapter, case, workdir)
    assert hit is not None and hit.case_id == "case_64.0"
    assert calls == ["case_64.0"], "a hit must re-read the output, not re-run the solver"

    # Change what the case computes and the cache must stop applying. Otherwise editing
    # a template or rebuilding the solver would silently keep reporting the old answer.
    adapter.stamp = "v2"
    assert _cached_result(adapter, case, workdir) is None


def test_an_adapter_without_fingerprinting_never_gets_a_cache_hit(tmp_path) -> None:
    """Opt-in per adapter: guessing would risk reporting stale numbers as fresh."""
    from vvkit.api import _cached_result, _record_cache
    from vvkit.runner.adapters import CaseSpec

    class Bare:
        pass

    case = CaseSpec(case_id="case_8.0", refinement_parameter="n", refinement_value=8)
    workdir = tmp_path / "case_8.0"
    workdir.mkdir()
    _record_cache(Bare(), case, workdir)
    assert not (workdir / ".vvkit-cache.json").exists()
    assert _cached_result(Bare(), case, workdir) is None
