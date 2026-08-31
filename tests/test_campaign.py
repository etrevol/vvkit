import json
import pytest
from pathlib import Path

from vvkit.campaign import load_campaign, run_campaign, report_campaign
from vvkit.config import ConfigError
from vvkit.report.campaign_report import CampaignIndex
from vvkit.config import load_config

def test_campaign_strict_keys(tmp_path: Path):
    yaml_file = tmp_path / "campaign.yaml"
    yaml_file.write_text("""
version: 1
name: strict_test
description: >-
  Testing
unknown_key: hello
studies:
  - path: study.yaml
""", encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown key 'unknown_key'"):
        load_campaign(yaml_file)

def test_campaign_report_from_fixtures(tmp_path: Path):
    # Setup campaign yaml
    camp_dir = tmp_path / "campaign"
    camp_dir.mkdir()
    camp_yaml = camp_dir / "campaign.yaml"
    camp_yaml.write_text("""
version: 1
name: my_campaign
studies:
  - path: s1/study.yaml
    label: Study One
  - path: s2/study.yaml
  - path: s3/study.yaml
""", encoding="utf-8")

    # Study 1: passed
    s1_dir = camp_dir / "s1"
    s1_dir.mkdir()
    s1_dir.joinpath("study.yaml").write_text("""
version: 1
name: s1_study
solver: {type: command, command: []}
mms: {operator: u, solution: u}
study: {type: spatial, refinement: {parameter: n, values: [2, 4, 8]}}
report: {formats: [json], output_dir: reports}
""", encoding="utf-8")
    s1_rep = s1_dir / "reports"
    s1_rep.mkdir()
    s1_rep.joinpath("s1_study.json").write_text(json.dumps({
        "schema_version": 1,
        "summary": {
            "name": "s1_study",
            "passed": True,
            "norms": [{"field_name": "u", "norm_name": "L1", "observed_order": 2.0, "expected_order": 2.0, "order_passed": True}],
            "case_costs": [{"case_id": "case_1", "refinement_value": 2.0, "wall_time_s": 1.5}]
        }
    }), encoding="utf-8")

    # Study 2: failed
    s2_dir = camp_dir / "s2"
    s2_dir.mkdir()
    s2_dir.joinpath("study.yaml").write_text("""
version: 1
name: s2_study
solver: {type: command, command: []}
mms: {operator: u, solution: u}
study: {type: spatial, refinement: {parameter: n, values: [2, 4, 8]}}
report: {formats: [json], output_dir: reports}
""", encoding="utf-8")
    s2_rep = s2_dir / "reports"
    s2_rep.mkdir()
    s2_rep.joinpath("s2_study.json").write_text(json.dumps({
        "schema_version": 1,
        "summary": {
            "name": "s2_study",
            "passed": False,
            "norms": [{"field_name": "u", "norm_name": "L1", "observed_order": 1.0, "expected_order": 2.0, "order_passed": False}],
            "case_costs": [{"case_id": "case_1", "refinement_value": 2.0, "wall_time_s": 2.0}]
        }
    }), encoding="utf-8")

    # Study 3: missing (no study.yaml or json) - just create empty dir so path resolves? No, missing JSON is fine.
    # We will create study.yaml but no json.
    s3_dir = camp_dir / "s3"
    s3_dir.mkdir()
    s3_dir.joinpath("study.yaml").write_text("""
version: 1
name: s3_study
solver: {type: command, command: []}
mms: {operator: u, solution: u}
study: {type: spatial, refinement: {parameter: n, values: [2, 4, 8]}}
report: {formats: [json], output_dir: reports}
""", encoding="utf-8")

    # Rebuild report
    success = report_campaign(camp_yaml)
    assert not success

    # Verify report JSON
    rep_json = camp_dir / "reports" / "index.json"
    assert rep_json.exists()
    
    data = json.loads(rep_json.read_text(encoding="utf-8"))
    assert data["campaign"] == "my_campaign"
    assert data["passed_count"] == 1
    assert data["failed_count"] == 1
    assert data["error_count"] == 1
    
    studies = data["studies"]
    assert len(studies) == 3
    assert studies[0]["label"] == "Study One"
    assert studies[0]["status"] == "passed"
    assert studies[0]["wall_time_s"] == 1.5
    
    assert studies[1]["label"] == "s2_study"
    assert studies[1]["status"] == "failed"
    
    assert studies[2]["label"] == "s3_study"
    assert studies[2]["status"] == "error"
    assert "Missing JSON report" in studies[2]["error_message"]

def test_campaign_run_failing_study_exits(tmp_path: Path):
    # test that run_campaign returns False when a study fails
    # actually we can reuse the above setup but we'd need to run solver. 
    # the solvers are missing, so run_study will fail with "SolverFailed" (or similar error) meaning status=error.
    camp_dir = tmp_path / "campaign_run"
    camp_dir.mkdir()
    camp_yaml = camp_dir / "campaign.yaml"
    camp_yaml.write_text("""
version: 1
name: my_campaign
studies:
  - path: s1/study.yaml
""", encoding="utf-8")

    s1_dir = camp_dir / "s1"
    s1_dir.mkdir()
    s1_dir.joinpath("study.yaml").write_text("""
version: 1
name: s1_study
solver: {type: command, command: ["nonexistent_solver"]}
mms: {operator: u, solution: u}
study: {type: spatial, refinement: {parameter: n, values: [2, 4, 8]}}
report: {formats: [json], output_dir: reports}
""", encoding="utf-8")
    
    success = run_campaign(camp_yaml, jobs=1, force=False)
    assert not success



def test_index_flags_a_result_whose_config_has_changed(tmp_path: Path):
    """A result computed under a config that has since been edited must say so.

    Compared by content, not mtime: writing the two files in a particular order, or
    editing a comment, makes one newer than the other while nothing that decides a
    verdict has moved.
    """
    from vvkit.campaign import _parse_study_json

    cfg = tmp_path / "study.yaml"
    cfg.write_text("name: s\nexpected_order: 2.0\n", encoding="utf-8")
    js = tmp_path / "s.json"

    def write(echo: str) -> None:
        js.write_text(json.dumps({"schema_version": 1, "summary": {
            "name": "s",
            "norms": [{"field_name": "rho", "norm_name": "L1",
                       "observed_order": 2.0, "expected_order": 2.0,
                       "order_passed": True}],
            "conservation_results": [],
            "environment": {"config_echo": echo},
        }}), encoding="utf-8")

    write(cfg.read_text(encoding="utf-8"))
    assert _parse_study_json(js, "s", None, cfg).stale is False

    cfg.write_text("name: s\nexpected_order: 4.0\n", encoding="utf-8")
    entry = _parse_study_json(js, "s", None, cfg)
    assert entry.stale is True
    assert entry.status == "passed"  # staleness is a warning, not a verdict
