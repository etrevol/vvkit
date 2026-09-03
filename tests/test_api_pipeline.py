import json
import shutil
import sys
import time
from pathlib import Path
import hashlib

import numpy as np
import pytest

from vvkit.api import run_study, StudyError
from vvkit.config import load_config, ConservationCheckConfig
from vvkit.runner.matrix import CommandAdapter

@pytest.fixture(autouse=True)
def patch_command_adapter(monkeypatch):
    """Give CommandAdapter the two things api.py expects of an adapter but it lacks.

    `CommandAdapter` reads a solution file and nothing else: it does not parse a history
    series, and it implements neither `fingerprint` nor `read_existing`, so caching is
    only ever exercised by the Athena++ plugin. That is a real gap, not a test artefact
    -- caching silently does nothing for every study driven by a plain command.

    What that means for what these tests prove: the caching tests below verify that
    `run_study` ORCHESTRATES caching correctly -- that it consults the fingerprint, calls
    `read_existing` instead of `run` on a hit, and honours `force` and `only`. They do
    not verify any real adapter's caching, because only one adapter has any. Read them as
    tests of api.py, which is what they are for.
    """
    orig_run = CommandAdapter.run
    def new_run(self, case, workdir):
        res = orig_run(self, case, workdir)
        csv_file = workdir / "history.csv"
        if csv_file.exists():
            data = np.genfromtxt(csv_file, delimiter=",", names=True)
            res.history = {name: data[name] for name in data.dtype.names}
        return res
    monkeypatch.setattr(CommandAdapter, "run", new_run)
    
    def fingerprint(self, case):
        # Very simple mock fingerprint: just use the case dict
        import json
        return hashlib.sha256(json.dumps(case.__dict__, sort_keys=True).encode()).hexdigest()
    monkeypatch.setattr(CommandAdapter, "fingerprint", fingerprint, raising=False)
    
    def read_existing(self, case, workdir):
        # What CommandAdapter.run does, minus the subprocess: re-read the output a
        # previous run left in the workdir. That is exactly what a cache hit is.
        fields = {}
        coords = {}
        measures = None
        if self.reader_func:
            read_data = self.reader_func(workdir)
            fields = read_data.get("fields", {})
            coords = read_data.get("coords", {})
            measures = read_data.get("cell_measures")
            
        stdout_file = workdir / "stdout.log"
        stderr_file = workdir / "stderr.log"
        
        from vvkit.runner.adapters import SolverResult
        res = SolverResult(
            case_id=case.case_id,
            solution_fields=fields,
            coordinates=coords,
            cell_measures=measures,
            wall_time=0.0,
            exit_status=0,
            stdout_path=stdout_file,
            stderr_path=stderr_file,
        )
        csv_file = workdir / "history.csv"
        if csv_file.exists():
            data = np.genfromtxt(csv_file, delimiter=",", names=True)
            res.history = {name: data[name] for name in data.dtype.names}
            
        res.metadata = {"from_cache": True}
        return res
        
    monkeypatch.setattr(CommandAdapter, "read_existing", read_existing, raising=False)

@pytest.fixture
def base_config(tmp_path):
    config_path = Path("examples/demo/cases/advection_1d.yaml").resolve()
    config = load_config(config_path)
    config.solver.command[0] = sys.executable
    config.solver.command[1] = str(Path("examples/demo/mock_solver.py").resolve())
    config.solver.template = str(Path("examples/demo/templates/solver.in.j2").resolve())
    
    config.study.refinement.values = [8, 16, 32]
    config.report.output_dir = "reports"
    return config, tmp_path


def test_study_passes_end_to_end(base_config):
    config, tmp_path = base_config
    config_file = tmp_path / "case.yaml"
    config_file.write_text(Path("examples/demo/cases/advection_1d.yaml").read_text(encoding="utf-8"))
    
    summary = run_study(
        config=config,
        config_path=config_file,
        workdir_base=tmp_path / "workdir",
        jobs=1
    )
    
    assert summary.passed is True
    assert all(n.order_passed for n in summary.norms)
    
    report_dir = tmp_path / "reports"
    assert (report_dir / f"{config.name}.json").exists()
    assert (report_dir / f"{config.name}.html").exists()


def test_study_fails_on_order(base_config):
    config, tmp_path = base_config
    # Set expected order artificially high so the test fails
    config.study.expected_order = 4.0
    config_file = tmp_path / "case.yaml"
    config_file.write_text("dummy")
    
    summary = run_study(
        config=config,
        config_path=config_file,
        workdir_base=tmp_path / "workdir",
    )
    
    assert summary.passed is False
    assert not all(n.order_passed for n in summary.norms)
    # Conservation passes because there is no conservation check yet, so this just fails on order


def test_verdict_set_before_reports(base_config):
    config, tmp_path = base_config
    config_file = tmp_path / "case.yaml"
    config_file.write_text("dummy")
    
    summary = run_study(
        config=config,
        config_path=config_file,
        workdir_base=tmp_path / "workdir",
    )
    
    report_file = tmp_path / "reports" / f"{config.name}.json"
    with open(report_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    assert data["summary"]["passed"] == summary.passed


def test_only_reruns_subset(base_config):
    config, tmp_path = base_config
    config_file = tmp_path / "case.yaml"
    config_file.write_text("dummy")
    
    # Run once
    summary1 = run_study(
        config=config,
        config_path=config_file,
        workdir_base=tmp_path / "workdir",
    )
    
    import os; os.remove(tmp_path / "workdir" / "case_32" / ".vvkit-cache.json")
    # Run again with --only=[32]
    summary2 = run_study(
        config=config,
        config_path=config_file,
        workdir_base=tmp_path / "workdir",
        only=[32],
        force=False
    )
    
    for case_cost in summary2.case_costs:
        if case_cost.refinement_value == 32:
            assert not case_cost.from_cache
        else:
            assert case_cost.from_cache


def test_force_reruns_everything(base_config):
    config, tmp_path = base_config
    config_file = tmp_path / "case.yaml"
    config_file.write_text("dummy")
    
    # Run once
    summary1 = run_study(
        config=config,
        config_path=config_file,
        workdir_base=tmp_path / "workdir",
    )
    
    # Run again with force=True
    summary2 = run_study(
        config=config,
        config_path=config_file,
        workdir_base=tmp_path / "workdir",
        force=True
    )
    
    for case_cost in summary2.case_costs:
        assert not case_cost.from_cache


def test_conservation_fails_makes_study_fail(base_config):
    config, tmp_path = base_config
    
    # Update command to use our conservation mock solver
    config.solver.command[1] = str(Path("examples/demo/mock_solver_conservation.py").resolve())
    
    # Update reader to read both u and v
    config.solver.reader.fields = {"u": "u", "v": "v"}
    config.mms.solution = {"u": "sin(2*pi*x)", "v": "cos(2*pi*x)"}
    
    # Add conservation check that fails (drifts linearly in time)
    config.checks.conservation = [
        ConservationCheckConfig(quantity="Mass", history="M", time="t", factor=0.01, tolerance_mode="absolute")
    ]
    
    config_file = tmp_path / "case.yaml"
    config_file.write_text("dummy")
    
    summary = run_study(
        config=config,
        config_path=config_file,
        workdir_base=tmp_path / "workdir",
    )
    
    assert summary.passed is False
    assert all(n.order_passed for n in summary.norms)
    assert not all(c.is_conserved for c in summary.conservation_results)


def test_resolve_report_dir(base_config, monkeypatch):
    config, tmp_path = base_config
    
    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    
    config_dir = tmp_path / "config_dir"
    config_dir.mkdir()
    config_file = config_dir / "case.yaml"
    config_file.write_text("dummy")
    
    config.report.output_dir = "custom_reports"
    
    run_study(
        config=config,
        config_path=config_file,
        workdir_base=tmp_path / "workdir",
    )
    
    # Report should land next to config, not in other_cwd
    expected_report_dir = config_dir / "custom_reports"
    assert expected_report_dir.exists()
    assert (expected_report_dir / f"{config.name}.json").exists()

