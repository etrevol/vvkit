import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any
import jinja2

@dataclass
class SeriesSummary:
    name: str  # e.g., "rho/L1"
    observed_order: float
    expected_order: float
    passed: bool

@dataclass
class StudyIndexEntry:
    label: str
    status: str  # "passed", "failed", "error"
    error_message: str | None = None
    series: list[SeriesSummary] = field(default_factory=list)
    wall_time_s: float = 0.0
    html_link: str | None = None
    #: The study's config has been edited since its result was written, so the numbers
    #: below were produced under a configuration that no longer exists. Silently the
    #: most misleading state an index can be in: everything looks current.
    stale: bool = False

@dataclass
class CampaignIndex:
    name: str
    description: str | None
    studies: list[StudyIndexEntry]
    passed_count: int
    failed_count: int
    error_count: int

def emit_campaign_json(index: CampaignIndex, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "schema_version": 1,
        "campaign": index.name,
        "description": index.description,
        "studies": [asdict(s) for s in index.studies],
        "passed_count": index.passed_count,
        "failed_count": index.failed_count,
        "error_count": index.error_count,
    }
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

CAMPAIGN_HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Campaign Report &mdash; {{ index.name }}</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 40px; background: #0f172a; color: #f8fafc; line-height: 1.5; }
        h1 { color: #38bdf8; font-weight: 600; border-bottom: 2px solid #334155; padding-bottom: 10px; }
        h2 { color: #94a3b8; font-weight: 500; margin-top: 0; }
        .card { background: #1e293b; padding: 25px; border-radius: 12px; margin-bottom: 25px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1), 0 2px 4px -1px rgba(0,0,0,0.06); }
        .badge-pass { background: #14532d; color: #4ade80; padding: 4px 12px; border-radius: 4px; font-weight: bold; font-size: 0.9em; }
        .badge-fail { background: #7f1d1d; color: #f87171; padding: 4px 12px; border-radius: 4px; font-weight: bold; font-size: 0.9em; }
        .badge-error { background: #7f1d1d; color: #fca5a5; padding: 4px 12px; border-radius: 4px; font-weight: bold; font-size: 0.9em; }
        .badge-stale { background: #451a03; color: #f59e0b; padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 0.75em; }
        table { width: 100%; border-collapse: collapse; margin-top: 15px; font-size: 0.9em; }
        th, td { padding: 10px 12px; border-bottom: 1px solid #334155; text-align: left; }
        th { color: #94a3b8; font-weight: 600; background: #0f172a; }
        a { color: #38bdf8; text-decoration: none; }
        a:hover { text-decoration: underline; }
        .mono { font-family: 'Consolas', 'Monaco', monospace; font-size: 0.9em; }
        .series-pass { color: #4ade80; }
        .series-fail { color: #f87171; }
    </style>
</head>
<body>
    <h1>Campaign: {{ index.name }}</h1>
    {% if index.description %}
    <p>{{ index.description }}</p>
    {% endif %}

    <div class="card">
        <h2>Overview</h2>
        <p>
            Passed: <span class="badge-pass">{{ index.passed_count }}</span> &nbsp;
            Failed: <span class="badge-fail">{{ index.failed_count }}</span> &nbsp;
            Errors: <span class="badge-error">{{ index.error_count }}</span>
        </p>

        <table>
            <tr>
                <th>Study</th>
                <th>Verdict</th>
                <th>Wall Time</th>
                <th>Series Results (Observed / Expected)</th>
            </tr>
            {% for study in index.studies %}
            <tr>
                <td>
                    {% if study.html_link %}
                    <strong><a href="{{ study.html_link }}">{{ study.label }}</a></strong>
                    {% else %}
                    <strong>{{ study.label }}</strong>
                    {% endif %}
                </td>
                <td>
                    {% if study.status == 'passed' %}
                    <span class="badge-pass">PASSED</span>
                    {% elif study.status == 'failed' %}
                    <span class="badge-fail">FAILED</span>
                    {% else %}
                    <span class="badge-error">ERROR</span>
                    {% endif %}
                    {% if study.stale %}
                    <br><span class="badge-stale" title="The study config has been edited since this result was written, so these numbers were produced under settings that no longer exist.">STALE</span>
                    {% endif %}
                </td>
                <td>
                    {% if study.status != 'error' %}
                    {{ "%.1f s"|format(study.wall_time_s) }}
                    {% else %}
                    &mdash;
                    {% endif %}
                </td>
                <td>
                    {% if study.status == 'error' %}
                    <span style="color: #fca5a5;">{{ study.error_message }}</span>
                    {% else %}
                        {% for s in study.series %}
                            <div style="margin-bottom: 4px;">
                                <span class="mono">{{ s.name }}</span>: 
                                <span class="{% if s.passed %}series-pass{% else %}series-fail{% endif %}">
                                    {{ "%.2f"|format(s.observed_order) }} / {{ "%.2f"|format(s.expected_order) }}
                                </span>
                            </div>
                        {% endfor %}
                    {% endif %}
                </td>
            </tr>
            {% endfor %}
        </table>
    </div>
</body>
</html>
"""

def emit_campaign_html(index: CampaignIndex, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = jinja2.Template(CAMPAIGN_HTML_TEMPLATE).render(index=index)
    output_path.write_text(rendered, encoding="utf-8")
