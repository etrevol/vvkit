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
