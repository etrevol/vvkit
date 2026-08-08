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

"""pytest plugin: collect a vvkit study as a test.

`pytest` proves the code runs; a convergence study proves the discretisation converges
at the claimed order. This makes the second one a test case, so a project can keep both
verdicts in one suite and one CI job.

    @pytest.mark.convergence(case="studies/diffusion/vvcase.yaml")
    def test_diffusion_is_second_order():
        pass

A study runs a solver, which for a real code means minutes to hours. Making that the
default would turn `pytest` from something you run constantly into something you avoid,
so a marked test is **skipped unless `--vvkit-run` is passed**. The skip names the flag,
because a test that silently does nothing is worse than one that is not there.

For finer control, ask for the `vvkit_study` fixture and inspect the result yourself:

    def test_orders(vvkit_study):
        summary = vvkit_study("studies/diffusion/vvcase.yaml")
        assert summary.norms[0].observed_order > 1.9
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest


def pytest_addoption(parser: Any) -> None:
    group = parser.getgroup("vvkit", "verification studies")
    group.addoption(
        "--vvkit-run",
        action="store_true",
        default=False,
        help="Execute studies marked with @pytest.mark.convergence (they run a solver).",
    )
    group.addoption(
        "--vvkit-jobs",
        type=int,
        default=1,
        metavar="N",
        help="Cases to run at once within each study (0 = one per CPU).",
    )


def pytest_configure(config: Any) -> None:
    config.addinivalue_line(
        "markers",
        "convergence(case): run the vvkit study in `case` and fail if its verdict does. "
        "Requires --vvkit-run; skipped otherwise.",
    )


def _run_study(config_path: Path, workdir: Path, jobs: int) -> Any:
    """Run one study in-process and return its result summary."""
    from vvkit.api import run_study
    from vvkit.config import load_config

    config_path = Path(config_path).resolve()
    return run_study(load_config(config_path), config_path, workdir, jobs)


@pytest.fixture
def vvkit_study(request: Any, tmp_path: Path) -> Any:
    """Run a vvcase file and hand back its JSON contract.

    Does not assert anything: a test that wants the raw numbers, or wants to be lenient
    about one norm, should be able to say so.
    """

    def _run(case: str | Path, workdir: str | Path | None = None) -> Any:
        base = Path(workdir) if workdir else tmp_path / "workdir"
        return _run_study(Path(case), base, request.config.getoption("--vvkit-jobs"))

    return _run


def pytest_runtest_setup(item: Any) -> None:
    marker = item.get_closest_marker("convergence")
    if marker is None:
        return
    if not item.config.getoption("--vvkit-run"):
        pytest.skip(
            "vvkit study not executed; pass --vvkit-run to run it (it invokes a solver)"
        )


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item: Any) -> None:
    """Run the study before the test body, and fail here if its verdict failed."""
    marker = item.get_closest_marker("convergence")
    if marker is None or not item.config.getoption("--vvkit-run"):
        return

    case = marker.kwargs.get("case") or (marker.args[0] if marker.args else None)
    if case is None:
        raise pytest.UsageError(
            f"{item.nodeid}: @pytest.mark.convergence needs a case, e.g. "
            f'@pytest.mark.convergence(case="studies/x/vvcase.yaml")'
        )

    workdir = Path(item.config.rootpath) / "workdir" / item.name
    summary = _run_study(Path(case), workdir, item.config.getoption("--vvkit-jobs"))
    item.vvkit_summary = summary

    if summary.passed:
        return

    failures = [
        f"{(n.field_name + '/') if n.field_name else ''}{n.norm_name}: "
        f"observed {n.observed_order:.3f} vs expected {n.expected_order:.3f}"
        + (f" ({n.analysis_error})" if n.analysis_error else "")
        for n in summary.norms
        if not n.order_passed
    ]
    leaks = [
        f"{c.quantity} @ {c.case_id or '?'}: imbalance {c.final_imbalance:.3e} "
        f"over tolerance {c.tolerance:.3e}"
        for c in summary.conservation_results
        if not c.is_conserved
    ]
    lines = [f"vvkit study '{summary.name}' failed:"]
    lines += [f"  order: {f}" for f in failures]
    lines += [f"  conservation: {leak}" for leak in leaks]
    pytest.fail("\n".join(lines), pytrace=False)
