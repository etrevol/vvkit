import difflib
import json
from pathlib import Path
from typing import Any, Literal
import os

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rich.console import Console

from vvkit.config import StrictModel, ConfigError
from vvkit.api import StudyError, resolve_report_dir, run_study
from vvkit.config import load_config
from vvkit.report.campaign_report import (
    CampaignIndex,
    StudyIndexEntry,
    SeriesSummary,
    emit_campaign_json,
    emit_campaign_html
)

class StudyItem(StrictModel):
    path: str
    label: str | None = None

class CampaignReportConfig(StrictModel):
    output_dir: str = "reports/"
    profile: Literal["working", "thesis", "oss", "ci"] = "working"

class CampaignConfig(StrictModel):
    version: int = 1
    name: str
    description: str | None = None
    studies: list[StudyItem]
    report: CampaignReportConfig = Field(default_factory=CampaignReportConfig)

def _campaign_model_at(loc: tuple[Any, ...]) -> type[BaseModel] | None:
    model: type[BaseModel] | None = CampaignConfig
    for part in loc:
        if model is None or not isinstance(part, str):
            return model
        field = model.model_fields.get(part)
        if field is None:
            return model
        annotation = field.annotation
        candidates = [annotation, *getattr(annotation, "__args__", ())]
        model = next(
            (c for c in candidates
             if isinstance(c, type) and issubclass(c, BaseModel)),
            None,
        )
    return model

def load_campaign(path: Path | str) -> CampaignConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level, got {type(data).__name__}.")

    try:
        return CampaignConfig.model_validate(data)
    except ValidationError as exc:
        lines = [f"{path} is not a valid vvcase file:"]
        for err in exc.errors():
            where = ".".join(str(p) for p in err["loc"][:-1]) or "<top level>"
            key = str(err["loc"][-1]) if err["loc"] else "?"
            if err["type"] == "extra_forbidden":
                owner = _campaign_model_at(err["loc"][:-1])
                known = sorted(owner.model_fields) if owner else []
                close = difflib.get_close_matches(key, known, n=1, cutoff=0.6)
                hint = f" Did you mean '{close[0]}'?" if close else ""
                lines.append(
                    f"  {where}: unknown key '{key}'.{hint}"
                    + (f" Valid keys here: {', '.join(known)}." if known else "")
                )
            else:
                lines.append(f"  {where}.{key}: {err['msg']}")
        raise ConfigError("\n".join(lines)) from exc

def _parse_study_json(json_path: Path, label: str, html_link: str | None,
                      config_path: Path | None = None) -> StudyIndexEntry:
    if not json_path.exists():
        return StudyIndexEntry(
            label=label,
            status="error",
            error_message="Missing JSON report"
        )
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        summary = data["summary"]
    except Exception as e:
        return StudyIndexEntry(
            label=label,
            status="error",
            error_message=f"Failed to read JSON: {e}"
        )
        
    series = []
    for norm in summary.get("norms", []):
        f_name = norm.get("field_name")
        n_name = norm.get("norm_name")
        s_name = f"{f_name}/{n_name}" if f_name else n_name
        series.append(SeriesSummary(
            name=s_name,
            observed_order=norm.get("observed_order", 0.0),
            expected_order=norm.get("expected_order", 0.0),
            passed=norm.get("order_passed", False)
        ))
        
    # Derive the verdict from the norms and the checks rather than trusting the stored
    # flag. This is the same formula run_study uses, not a second opinion -- and it has
    # to be derived, because every study JSON written before the verdict was settled
    # ahead of the emitters stores passed=false however well the study went. An index
    # built on the stored value reports a campaign of thirteen successes as one.
    norms = summary.get("norms") or []
    checks = summary.get("conservation_results") or []
    passed = bool(
        norms
        and all(n.get("order_passed", False) for n in norms)
        and all(c.get("is_conserved", False) for c in checks)
    )
    wall_time = sum(c.get("wall_time_s", 0.0) for c in summary.get("case_costs", []))

    # A result computed under a config that has since changed was produced under
    # settings that no longer exist -- a different expected order, a different
    # tolerance, a different ladder. Nothing in the numbers gives that away, which makes
    # it the most misleading state an index can be in: every row looks current.
    #
    # Compared by content, not by mtime. The report already carries the config it ran
    # with, in environment.config_echo, and mtimes are noise: editing a comment or
    # merely writing the files in a particular order makes one newer than the other
    # while nothing that decides a verdict has moved.
    stale = False
    if config_path is not None:
        echoed = (summary.get("environment") or {}).get("config_echo")
        if echoed is not None:
            try:
                stale = config_path.read_text(encoding="utf-8") != echoed
            except OSError:
                stale = False

    return StudyIndexEntry(
        label=label,
        status="passed" if passed else "failed",
        series=series,
        wall_time_s=wall_time,
        html_link=html_link,
        stale=stale,
    )

def _build_campaign_index(config: CampaignConfig, config_path: Path) -> CampaignIndex:
    base_dir = config_path.parent
    entries = []
    passed = 0
    failed = 0
    errors = 0
    
    campaign_report_dir = base_dir / config.report.output_dir
    
    for study_item in config.studies:
        study_yaml_path = base_dir / study_item.path
        if not study_yaml_path.exists():
            entries.append(StudyIndexEntry(
                label=study_item.label or study_yaml_path.stem,
                status="error",
                error_message=f"Study config {study_item.path} not found"
            ))
            errors += 1
            continue
            
        try:
            study_config = load_config(study_yaml_path)
            study_report_dir = resolve_report_dir(study_config, study_yaml_path)
            json_path = study_report_dir / f"{study_config.name}.json"
            html_path = study_report_dir / f"{study_config.name}.html"
            
            # calculate relative html link
            if html_path.exists() or json_path.exists():
                try:
                    rel_html = os.path.relpath(html_path, campaign_report_dir)
                    # use posix path for urls
                    rel_html = Path(rel_html).as_posix()
                except ValueError:
                    rel_html = None
            else:
                rel_html = None
                
            entry = _parse_study_json(json_path, study_item.label or study_config.name, rel_html, study_yaml_path)
            entries.append(entry)
            if entry.status == "passed": passed += 1
            elif entry.status == "failed": failed += 1
            else: errors += 1
        except Exception as e:
            entries.append(StudyIndexEntry(
                label=study_item.label or study_yaml_path.stem,
                status="error",
                error_message=str(e)
            ))
            errors += 1
            
    return CampaignIndex(
        name=config.name,
        description=config.description,
        studies=entries,
        passed_count=passed,
        failed_count=failed,
        error_count=errors
    )

def report_campaign(config_path: Path) -> bool:
    try:
        config = load_campaign(config_path)
    except ConfigError as exc:
        raise RuntimeError(str(exc)) from exc
        
    index = _build_campaign_index(config, config_path)
    
    out_dir = config_path.parent / config.report.output_dir
    emit_campaign_json(index, out_dir / "index.json")
    emit_campaign_html(index, out_dir / "index.html")
    
    return index.failed_count == 0 and index.error_count == 0

def run_campaign(config_path: Path, jobs: int, force: bool, console: Console | None = None) -> bool:
    if console is None:
        console = Console(quiet=True)

    try:
        config = load_campaign(config_path)
    except ConfigError as exc:
        raise RuntimeError(str(exc)) from exc

    base_dir = config_path.parent
    
    for study_item in config.studies:
        study_yaml_path = base_dir / study_item.path
        if not study_yaml_path.exists():
            console.print(f"[bold red]Study config {study_item.path} not found[/bold red]")
            continue
            
        try:
            study_config = load_config(study_yaml_path)
            workdir_base = study_yaml_path.parent / "workdir"
            
            console.print(f"[bold cyan]Running study: {study_item.path}[/bold cyan]")
            try:
                run_study(study_config, study_yaml_path, workdir_base, jobs, console=console, force=force)
            except StudyError as e:
                console.print(f"[bold red]Study error for {study_item.path}: {e}[/bold red]")
            except Exception as e:  # noqa: BLE001 -- see below
                # Deliberately broad. The entire point of a campaign runner is to run
                # every study and report which of them failed; letting one study's
                # exception escape kills the run and loses the results of the studies
                # that had already succeeded. A missing solver binary raises
                # FileNotFoundError, not StudyError, and used to take the campaign with
                # it. The study is recorded as failed by the index, which finds no JSON
                # for it, so nothing is swallowed -- only kept from being fatal.
                console.print(
                    f"[bold red]{study_item.path} raised {type(e).__name__}: {e}[/bold red]"
                )
        except ConfigError as e:
            console.print(f"[bold red]Config error for {study_item.path}: {e}[/bold red]")
            
    # Then rebuild the index
    return report_campaign(config_path)
