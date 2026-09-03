import json
from pathlib import Path
from typer.testing import CliRunner
from vvkit.cli.main import app

runner = CliRunner()

def make_json(path: Path, config_echo: str | None = None) -> None:
    data = {
        "schema_version": 1,
        "summary": {
            "name": "test_study",
            "norms": [],
            "passed": True
        }
    }
    if config_echo is not None:
        data["summary"]["environment"] = {"config_echo": config_echo, "vvkit_version": "1.0", "platform": "test", "timestamp": "now", "python_version": "3.10"}
    path.write_text(json.dumps(data), encoding="utf-8")

def test_report_no_config(tmp_path: Path):
    json_path = tmp_path / "result.json"
    make_json(json_path, "original_config")
    
    result = runner.invoke(app, ["report", str(json_path), "--output-dir", str(tmp_path)])
    assert result.exit_code == 0
    assert "Warning" not in result.stdout
    assert "STALE" not in (tmp_path / "test_study.html").read_text(encoding="utf-8")

def test_report_unchanged_config(tmp_path: Path):
    json_path = tmp_path / "result.json"
    config_path = tmp_path / "vvcase.yaml"
    config_text = "version: 1\nname: test\n"
    config_path.write_text(config_text, encoding="utf-8")
    make_json(json_path, config_text)
    
    result = runner.invoke(app, ["report", str(json_path), "--output-dir", str(tmp_path), "--config", str(config_path)])
    assert result.exit_code == 0
    assert "Warning" not in result.stdout
    
    html = (tmp_path / "test_study.html").read_text(encoding="utf-8")
    assert "STALE" not in html
    
    out_json = json.loads((tmp_path / "test_study.json").read_text(encoding="utf-8"))
    assert not out_json["summary"].get("config_stale", False)

def test_report_stale_config(tmp_path: Path):
    json_path = tmp_path / "result.json"
    config_path = tmp_path / "vvcase.yaml"
    config_path.write_text("version: 1\nname: changed\n", encoding="utf-8")
    make_json(json_path, "version: 1\nname: original\n")
    
    for profile in ["working", "thesis", "oss", "ci"]:
        result = runner.invoke(app, ["report", str(json_path), "--output-dir", str(tmp_path), "--config", str(config_path), "--profile", profile])
        assert result.exit_code == 0
        assert "Warning" in result.stdout
        assert "computed under a configuration" in result.stdout
        assert str(config_path.name) in result.stdout
        
        html = (tmp_path / "test_study.html").read_text(encoding="utf-8")
        assert "STALE" in html
        assert "computed under a configuration that has since changed" in html
        
        out_json = json.loads((tmp_path / "test_study.json").read_text(encoding="utf-8"))
        assert out_json["summary"].get("config_stale", False)

def test_report_no_environment_echo(tmp_path: Path):
    json_path = tmp_path / "result.json"
    config_path = tmp_path / "vvcase.yaml"
    config_path.write_text("version: 1\nname: changed\n", encoding="utf-8")
    make_json(json_path, None)  # No environment/config_echo
    
    result = runner.invoke(app, ["report", str(json_path), "--output-dir", str(tmp_path), "--config", str(config_path)])
    assert result.exit_code == 0
    assert "Warning" not in result.stdout
    
    html = (tmp_path / "test_study.html").read_text(encoding="utf-8")
    assert "STALE" not in html
