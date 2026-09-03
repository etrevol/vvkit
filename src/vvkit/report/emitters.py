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

"""HTML, JSON, and JUnit XML emitters for verification study reports."""

import base64
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import jinja2


@dataclass
class GCITableRow:
    """A single row in the GCI detail table."""
    grid_triplet: str
    gci_fine: float
    safety_factor: float
    asymptotic_ratio: float | None
    is_asymptotic: bool
    convergence_condition_rc: float
    convergence_state: str


@dataclass
class EnvironmentInfo:
    """Provenance metadata for reproducibility."""
    vvkit_version: str
    platform: str
    timestamp: str
    python_version: str
    config_echo: str


@dataclass
class SolverInfo:
    """What produced the numbers, for someone trying to reproduce them later.

    The report used to echo the vvcase and stop there, which identifies the *question*
    and says nothing about the *answer*: two binaries built from different revisions of
    a problem generator produce different orders from the same config, and nothing in
    the report distinguished them.
    """
    executable: str = ""
    executable_sha256: str = ""
    source_tree: str = ""
    source_rev: str = ""
    build_state: str = ""
    input_rendered: str = ""


@dataclass
class CaseCost:
    """What one refinement level cost to compute."""
    case_id: str
    refinement_value: float
    wall_time_s: float = 0.0
    cycles: float | None = None
    zone_cycles: float | None = None
    zone_cycles_per_sec: float | None = None
    from_cache: bool = False


@dataclass
class MMSDiagnostics:
    """MMS-specific diagnostic information."""
    operator_str: str
    solution_str: str
    vanished_terms: list[str]
    is_positive: bool


@dataclass
class ConservationResultSummary:
    """Summary of a single conservation check."""
    quantity: str
    field_name: str
    is_conserved: bool
    final_imbalance: float
    departure_step: int | None
    plot_image_path: Path | None = None
    #: Which refinement case produced this budget. A budget is a property of one run,
    #: not of a study, so a summary that does not name its run cannot be acted on.
    case_id: str = ""
    #: The bound the imbalance was compared against.
    tolerance: float = 0.0


@dataclass
class NormResultSummary:
    """Per-norm convergence metrics."""
    norm_name: str
    observed_order: float
    expected_order: float
    std_err: float | None
    r_squared: float | None
    order_passed: bool
    gci_fine: float
    asymptotic_ratio: float | None
    is_asymptotic: bool
    convergence_state: str
    pairwise_orders: list[float] = field(default_factory=list)
    errors_per_grid: list[float] = field(default_factory=list)
    #: Which measured field this norm belongs to. A system of equations produces one
    #: entry per (field, norm) instead of collapsing to whichever variable came first.
    field_name: str = ""
    #: Why this norm could not be analysed, if it could not be. A norm that fails
    #: diagnostics is reported as failed, never silently omitted from the study.
    analysis_error: str | None = None
    #: The system response quantity on the finest grid, and its Richardson limit as
    #: h -> 0. ASME V&V 20 asks for the extrapolated value beside the measured one;
    #: without it the GCI is a band around a number the report never states.
    functional_fine: float | None = None
    extrapolated_value: float | None = None


@dataclass
class StudyResultSummary:
    """Complete result contract for a verification study."""
    name: str
    norms: list[NormResultSummary]
    plot_image_path: Path | None = None
    grid_sizes: list[float] = field(default_factory=list)
    gci_table: list[GCITableRow] = field(default_factory=list)
    environment: EnvironmentInfo | None = None
    mms_diagnostics: MMSDiagnostics | None = None
    conservation_results: list[ConservationResultSummary] = field(default_factory=list)
    solver: SolverInfo | None = None
    case_costs: list[CaseCost] = field(default_factory=list)
    #: The verdict. Every norm met its expected order and every budget closed. Carried
    #: on the contract so a caller does not have to re-derive it from the parts, and so
    #: the exit code and the JSON can never disagree.
    passed: bool = False
    config_stale: bool = False


def _serialize_summary(summary: StudyResultSummary) -> dict[str, Any]:
    """Convert StudyResultSummary to a JSON-safe dictionary."""
    d = asdict(summary)
    if d.get("plot_image_path"):
        d["plot_image_path"] = str(d["plot_image_path"])
    for cr in d.get("conservation_results", []):
        if cr.get("plot_image_path"):
            cr["plot_image_path"] = str(cr["plot_image_path"])
    return d


def emit_json_report(summary: StudyResultSummary, output_path: Path) -> None:
    """Emit machine-readable JSON report contract."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "schema_version": 1,
        "summary": _serialize_summary(summary),
    }
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def emit_html_report(
    summary: StudyResultSummary,
    output_path: Path,
    profile: str = "working",
) -> None:
    """Emit self-contained offline HTML report with embedded plots.

    The report includes: metrics dashboard, pairwise order table, error table,
    GCI table, convergence plot, asymptotic diagnostics, MMS diagnostics,
    conservation results, and environment provenance.
    Cites: PROJECT_SPEC.md Milestone M5.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_b64 = ""
    plot_svg = ""
    if summary.plot_image_path and summary.plot_image_path.exists():
        plot_b64 = base64.b64encode(summary.plot_image_path.read_bytes()).decode("utf-8")
        svg_path = summary.plot_image_path.with_suffix(".svg")
        if svg_path.exists():
            plot_svg = svg_path.read_text(encoding="utf-8")

    cons_plots_b64: dict[str, str] = {}
    cons_plots_svg: dict[str, str] = {}
    for cr in summary.conservation_results:
        if cr.plot_image_path and cr.plot_image_path.exists():
            cons_plots_b64[cr.quantity] = base64.b64encode(
                cr.plot_image_path.read_bytes()
            ).decode("utf-8")
            svg_path = cr.plot_image_path.with_suffix(".svg")
            if svg_path.exists():
                cons_plots_svg[cr.quantity] = svg_path.read_text(encoding="utf-8")

    # Load brand assets
    asset_dir = Path(__file__).parent.parent.parent.parent / "design" / "assets"
    banner_svg = ""
    wordmark_light_svg = ""
    wordmark_dark_svg = ""
    if (asset_dir / "banner.svg").exists():
        banner_svg = (asset_dir / "banner.svg").read_text(encoding="utf-8")
    if (asset_dir / "wordmark-light.svg").exists():
        wordmark_light_svg = (asset_dir / "wordmark-light.svg").read_text(encoding="utf-8")
    if (asset_dir / "wordmark-dark.svg").exists():
        wordmark_dark_svg = (asset_dir / "wordmark-dark.svg").read_text(encoding="utf-8")

    # The verdict is the contract's. This used to recompute it from the order
    # verdicts alone, so a study whose mass budget had failed still rendered a green
    # PASSED while the CLI that produced it exited non-zero.
    all_passed = summary.passed

    max_pairwise = max((len(ns.pairwise_orders) for ns in summary.norms), default=0)

    html_template = _HTML_TEMPLATE
    # One field is the common case and a Field column would be dead weight there; a
    # system of equations is the case where its absence made the report unreadable,
    # since eight rows all labelled L1/L2 name no variable at all.
    multi_field = len({ns.field_name for ns in summary.norms if ns.field_name}) > 1

    rendered = jinja2.Template(html_template).render(
        summary=summary,
        plot_b64=plot_b64,
        plot_svg=plot_svg,
        cons_plots_b64=cons_plots_b64,
        cons_plots_svg=cons_plots_svg,
        banner_svg=banner_svg,
        wordmark_light_svg=wordmark_light_svg,
        wordmark_dark_svg=wordmark_dark_svg,
        all_passed=all_passed,
        max_pairwise=max_pairwise,
        profile=profile,
        multi_field=multi_field,
    )
    output_path.write_text(rendered, encoding="utf-8")


def emit_junit_xml(summary: StudyResultSummary, output_path: Path) -> None:
    """Emit JUnit XML for CI integration with actionable failure messages."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    testcases = ""
    failures = 0
    for norm in summary.norms:
        failure_element = ""
        if not norm.order_passed:
            failures += 1
            tol = abs(norm.observed_order - norm.expected_order)
            asymp_str = (
                f"within asymptotic range (R={norm.asymptotic_ratio:.3f})"
                if norm.is_asymptotic
                else "outside asymptotic range"
            )
            err_msg = (
                f"Observed order {norm.observed_order:.2f} != expected "
                f"{norm.expected_order:.2f} (delta={tol:.2f}); "
                f"convergence is {norm.convergence_state}, {asymp_str}"
            )
            if norm.is_asymptotic and norm.convergence_state == "monotonic":
                err_msg += " — discretization is the likely cause"
            failure_element = f'\n            <failure message="{err_msg}"/>'

        series = f"{norm.field_name}_{norm.norm_name}" if norm.field_name else norm.norm_name
        testcases += f"""\n        <testcase name="{summary.name}_{series}" classname="vvkit.convergence">{failure_element}\n        </testcase>"""

    # A budget that does not close is a failed study, so it has to be a failed test.
    # CI reading this file used to see only the order verdicts and stay green through a
    # broken conservation check.
    for cons in summary.conservation_results:
        failure_element = ""
        if not cons.is_conserved:
            failures += 1
            msg = (
                f"{cons.quantity} not conserved in {cons.case_id or 'the run'}: "
                f"final imbalance {cons.final_imbalance:.3e} exceeds "
                f"tolerance {cons.tolerance:.3e}"
            )
            if cons.departure_step is not None:
                msg += f"; first departure at step {cons.departure_step}"
            failure_element = f'\n            <failure message="{msg}"/>'
        label = f"{cons.quantity}_{cons.case_id}" if cons.case_id else cons.quantity
        testcases += f"""\n        <testcase name="{summary.name}_{label}" classname="vvkit.conservation">{failure_element}\n        </testcase>"""

    total = len(summary.norms) + len(summary.conservation_results)
    xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<testsuites>
    <testsuite name="vvkit" tests="{total}" failures="{failures}" errors="0">{testcases}
    </testsuite>
</testsuites>
"""
    output_path.write_text(xml_content, encoding="utf-8")


_HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>vvkit Report — {{ summary.name }}</title>
    <style>
        {% if profile == 'oss' %}
        :root {
            --bg: #ffffff; --text: #0f172a; --card-bg: #f8fafc; --card-border: #e2e8f0; --th-bg: #f1f5f9; --th-text: #475569; --border: #cbd5e1; --h1: #0ea5e9; --h2: #475569; --link: #0ea5e9; --pre-bg: #f1f5f9; --pre-text: #334155;
        }
        @media (prefers-color-scheme: dark) {
            :root {
                --bg: #0f172a; --text: #f8fafc; --card-bg: #1e293b; --card-border: transparent; --th-bg: #0f172a; --th-text: #94a3b8; --border: #334155; --h1: #38bdf8; --h2: #94a3b8; --link: #38bdf8; --pre-bg: #0f172a; --pre-text: #cbd5e1;
            }
        }
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 40px; background: var(--bg); color: var(--text); line-height: 1.5; }
        h1 { color: var(--h1); font-weight: 600; border-bottom: 2px solid var(--border); padding-bottom: 10px; }
        h2 { color: var(--h2); font-weight: 500; margin-top: 0; }
        .card { background: var(--card-bg); padding: 25px; border-radius: 12px; margin-bottom: 25px; border: 1px solid var(--card-border); }
        th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: center; }
        th { color: var(--th-text); font-weight: 600; background: var(--th-bg); }
        details pre { background: var(--pre-bg); color: var(--pre-text); padding: 15px; border-radius: 8px; overflow-x: auto; font-size: 0.85em; margin-top: 8px; }
        summary { cursor: pointer; color: var(--link); font-weight: 500; }
        {% elif profile == 'thesis' %}
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 40px; background: #ffffff; color: #1e293b; line-height: 1.5; }
        h1 { color: #0ea5e9; font-weight: 600; border-bottom: 2px solid #e2e8f0; padding-bottom: 10px; }
        h2 { color: #475569; font-weight: 500; margin-top: 0; }
        .card { background: #f8fafc; padding: 25px; border-radius: 12px; margin-bottom: 25px; border: 1px solid #e2e8f0; }
        th, td { padding: 10px 12px; border-bottom: 1px solid #e2e8f0; text-align: center; }
        th { color: #475569; font-weight: 600; background: #f1f5f9; }
        details pre { background: #f1f5f9; color: #334155; padding: 15px; border-radius: 8px; overflow-x: auto; font-size: 0.85em; margin-top: 8px; }
        summary { cursor: pointer; color: #0ea5e9; font-weight: 500; }
        @media print {
            body, .card, th, td, h1, h2, details pre, .footer { background: transparent !important; color: black !important; border-color: #94a3b8 !important; }
            .card { break-inside: avoid; border: none; padding: 0; margin-bottom: 20px; box-shadow: none; }
            @page { margin: 1in; }
            summary { pointer-events: none; }
            summary::-webkit-details-marker { display: none; }
            details > *:not(summary) { display: block !important; }
            details summary { display: none; }
        }
        {% else %}
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 40px; background: #0f172a; color: #f8fafc; line-height: 1.5; }
        h1 { color: #38bdf8; font-weight: 600; border-bottom: 2px solid #334155; padding-bottom: 10px; }
        h2 { color: #94a3b8; font-weight: 500; margin-top: 0; }
        .card { background: #1e293b; padding: 25px; border-radius: 12px; margin-bottom: 25px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1), 0 2px 4px -1px rgba(0,0,0,0.06); }
        th, td { padding: 10px 12px; border-bottom: 1px solid #334155; text-align: center; }
        th { color: #94a3b8; font-weight: 600; background: #0f172a; }
        details pre { background: #0f172a; color: #cbd5e1; padding: 15px; border-radius: 8px; overflow-x: auto; font-size: 0.85em; margin-top: 8px; }
        summary { cursor: pointer; color: #38bdf8; font-weight: 500; }
        {% endif %}

        .badge-pass { background: #14532d; color: #4ade80; padding: 4px 12px; border-radius: 4px; font-weight: bold; font-size: 0.9em; }
        .badge-fail { background: #7f1d1d; color: #f87171; padding: 4px 12px; border-radius: 4px; font-weight: bold; font-size: 0.9em; }
        .badge-warn { background: #451a03; color: #f59e0b; padding: 4px 12px; border-radius: 4px; font-weight: bold; font-size: 0.9em; }
        .badge-verdict { font-size: 1.1em; padding: 6px 16px; border-radius: 6px; margin-left: 15px; vertical-align: middle; }
        table { width: 100%; border-collapse: collapse; margin-top: 15px; font-size: 0.9em; }
        td:first-child, th:first-child { text-align: left; }
        .plot-container { text-align: center; margin-top: 20px; }
        .plot-container img, .plot-container svg { max-width: 100%; border-radius: 8px; border: 1px solid {% if profile in ['oss','thesis'] %}#e2e8f0{% else %}#334155{% endif %}; }
        .alert-warning { background: {% if profile in ['oss','thesis'] %}#fffbeb{% else %}#451a03{% endif %}; border-left: 4px solid #f59e0b; padding: 12px; margin-top: 15px; border-radius: 4px; }
        .alert-critical { background: {% if profile in ['oss','thesis'] %}#fff1f2{% else %}#4c0519{% endif %}; border-left: 4px solid #e11d48; padding: 12px; margin-top: 15px; border-radius: 4px; }
        .alert-info { background: {% if profile in ['oss','thesis'] %}#f0f9ff{% else %}#0c2d48{% endif %}; border-left: 4px solid #38bdf8; padding: 12px; margin-top: 15px; border-radius: 4px; }
        .footer { margin-top: 30px; padding: 20px; background: {% if profile in ['oss','thesis'] %}#f8fafc{% else %}#1e293b{% endif %}; border-radius: 12px; font-size: 0.85em; color: {% if profile in ['oss','thesis'] %}#475569{% else %}#64748b{% endif %}; }
        .footer strong { color: {% if profile in ['oss','thesis'] %}#475569{% else %}#94a3b8{% endif %}; }
        details { margin-top: 10px; }
        .mono { font-family: 'Consolas', 'Monaco', monospace; font-size: 0.9em; }
        .text-warn { color: #f59e0b; }
        .text-ok { color: #4ade80; }
        .text-err { color: #f87171; }
    </style>
</head>
<body>
    {% if profile == 'oss' and banner_svg %}
    <div style="text-align: center; margin-bottom: 20px;">
        {{ banner_svg | safe }}
    </div>
    {% endif %}

    <h1>vvkit Verification Report: {{ summary.name }}
        {% if all_passed %}
        <span class="badge-pass badge-verdict">PASSED</span>
        {% else %}
        <span class="badge-fail badge-verdict">FAILED</span>
        {% endif %}
        {% if summary.config_stale %}
        <span class="badge-warn badge-verdict">STALE</span>
        {% endif %}
    </h1>

    {% if summary.config_stale %}
    <div class="alert-warning">
        The result was computed under a configuration that has since changed. The numbers are real but may answer a different question.
    </div>
    {% endif %}

    <div class="card">
        <h2>Convergence Metrics</h2>
        {% if profile == 'thesis' %}
        <p>
            {% set passed_norms = summary.norms | selectattr("order_passed") | list %}
            {% if passed_norms|length == summary.norms|length %}
            The observed order of accuracy matches the expected order within tolerance for all evaluated norms. This confirms that the discretization scheme achieves the formal order of accuracy on this sequence of grids.
            {% elif passed_norms|length == 0 %}
            The observed order of accuracy fails to match the expected order for all norms. The discretization does not exhibit the expected convergence rate.
            {% else %}
            The observed order of accuracy matches the expected order for some, but not all, evaluated norms. Specifically, {{ passed_norms|length }} out of {{ summary.norms|length }} norms converged at the expected rate.
            {% endif %}
        </p>
        {% endif %}
        <table>
            <tr>
                {% if multi_field %}
                <th>Field
                    {% if profile == 'oss' %}<details><summary>?</summary>The solution variable being analyzed.</details>{% endif %}
                </th>
                {% endif %}
                <th>Norm
                    {% if profile == 'oss' %}<details><summary>?</summary>The mathematical norm used to measure the error (e.g., L1, L2, L&infin;).</details>{% endif %}
                </th>
                <th>Observed p
                    {% if profile == 'oss' %}<details><summary>?</summary>The rate at which the error decreases as the grid is refined, measured from the data.</details>{% endif %}
                </th>
                <th>Expected p
                    {% if profile == 'oss' %}<details><summary>?</summary>The theoretical convergence rate based on the numerical methods used.</details>{% endif %}
                </th>
                <th>Std Err
                    {% if profile == 'oss' %}<details><summary>?</summary>Standard error of the slope in the log-log fit.</details>{% endif %}
                </th>
                <th>R&sup2;
                    {% if profile == 'oss' %}<details><summary>?</summary>Coefficient of determination for the log-log fit, measuring how well the data points align.</details>{% endif %}
                </th>
                <th>GCI (Fine)
                    {% if profile == 'oss' %}<details><summary>?</summary>Grid Convergence Index for the finest grid, an estimate of numerical uncertainty.</details>{% endif %}
                </th>
                <th>R (Asymp.)
                    {% if profile == 'oss' %}<details><summary>?</summary>Asymptotic ratio; values close to 1 indicate the solutions are in the asymptotic range.</details>{% endif %}
                </th>
                <th>Conv. State
                    {% if profile == 'oss' %}<details><summary>?</summary>Whether the convergence is monotonic, oscillatory, or divergent.</details>{% endif %}
                </th>
                <th>Verdict
                    {% if profile == 'oss' %}<details><summary>?</summary>Whether the observed order matches the expected order within tolerance.</details>{% endif %}
                </th>
            </tr>
            {% for norm in summary.norms %}
            <tr>
                {% if multi_field %}<td><strong>{{ norm.field_name or "&mdash;" }}</strong></td>{% endif %}
                <td><strong>{{ norm.norm_name }}</strong></td>
                <td>{{ "%.4f"|format(norm.observed_order) }}</td>
                <td>{{ "%.1f"|format(norm.expected_order) }}</td>
                <td>{% if norm.std_err is not none %}{{ "%.2e"|format(norm.std_err) }}{% else %}N/A{% endif %}</td>
                <td>{% if norm.r_squared is not none %}{{ "%.5f"|format(norm.r_squared) }}{% else %}N/A{% endif %}</td>
                <td class="mono">{{ "%.3e"|format(norm.gci_fine) }}</td>
                <td>{% if norm.asymptotic_ratio is not none %}{{ "%.4f"|format(norm.asymptotic_ratio) }}{% else %}N/A{% endif %}</td>
                <td>{{ norm.convergence_state }}</td>
                <td>{% if norm.order_passed %}<span class="badge-pass">PASS</span>{% else %}<span class="badge-fail">FAIL</span>{% endif %}</td>
            </tr>
            {% endfor %}
        </table>
        {% for norm in summary.norms if norm.analysis_error %}
        <div class="alert-critical">
            <strong>Not analysable ({{ norm.field_name }}{% if norm.field_name %}/{% endif %}{{ norm.norm_name }}):</strong>
            {{ norm.analysis_error }}
        </div>
        {% endfor %}
    </div>

    {% if profile != 'ci' %}
    {# ---- Section 1b: Richardson extrapolation ---- #}
    {% set extrapolated = summary.norms | selectattr("extrapolated_value", "ne", None) | list %}
    {% if extrapolated %}
    <div class="card">
        <h2>Richardson Extrapolation</h2>
        <p style="color:{% if profile in ['oss','thesis'] %}#475569{% else %}#64748b{% endif %};">The system response quantity is the volume-weighted mean
        of the field. GCI is a band around the h &rarr; 0 estimate below, so a report that
        quotes the band without the value it brackets is quoting half an answer.</p>
        <table>
            <tr>
                <th>Field</th><th>Norm</th>
                <th>f (finest grid)</th><th>f (h &rarr; 0)</th><th>Relative shift</th>
            </tr>
            {% for norm in extrapolated %}
            <tr>
                <td><strong>{{ norm.field_name or "&mdash;" }}</strong></td>
                <td>{{ norm.norm_name }}</td>
                <td class="mono">{% if norm.functional_fine is not none %}{{ "%.8e"|format(norm.functional_fine) }}{% else %}&mdash;{% endif %}</td>
                <td class="mono">{{ "%.8e"|format(norm.extrapolated_value) }}</td>
                <td class="mono">{% if norm.functional_fine %}{{ "%.3e"|format((norm.extrapolated_value - norm.functional_fine) / norm.functional_fine) }}{% else %}&mdash;{% endif %}</td>
            </tr>
            {% endfor %}
        </table>
    </div>
    {% endif %}

    {# ---- Section 2: Pairwise Order Detail ---- #}
    {% if max_pairwise > 0 %}
    <div class="card">
        <h2>Pairwise Observed Orders</h2>
        <p style="color:{% if profile in ['oss','thesis'] %}#475569{% else %}#64748b{% endif %};">Per-grid-pair orders reveal whether p is drifting (a sign coarse grids are outside the asymptotic range).</p>
        <table>
            <tr>
                <th>Grid Pair</th>
                {% for norm in summary.norms %}<th>{{ norm.field_name }}{% if norm.field_name %}/{% endif %}{{ norm.norm_name }}</th>{% endfor %}
            </tr>
            {% for i in range(max_pairwise) %}
            <tr>
                <td class="mono">
                    {% if summary.grid_sizes|length > i + 1 %}
                    {{ "%.4g"|format(summary.grid_sizes[i]) }} &rarr; {{ "%.4g"|format(summary.grid_sizes[i+1]) }}
                    {% else %}
                    pair {{ i + 1 }}
                    {% endif %}
                </td>
                {% for norm in summary.norms %}
                <td>{% if i < norm.pairwise_orders|length %}{{ "%.4f"|format(norm.pairwise_orders[i]) }}{% else %}&mdash;{% endif %}</td>
                {% endfor %}
            </tr>
            {% endfor %}
        </table>
    </div>
    {% endif %}

    {# ---- Section 3: Error Table ---- #}
    {% if summary.grid_sizes %}
    <div class="card">
        <h2>Error Norms per Grid Level</h2>
        <table>
            <tr>
                <th>Grid Size (h)</th>
                {% for norm in summary.norms %}<th>{{ norm.field_name }}{% if norm.field_name %}/{% endif %}{{ norm.norm_name }}</th>{% endfor %}
            </tr>
            {% for i in range(summary.grid_sizes|length) %}
            <tr>
                <td class="mono">{{ "%.4e"|format(summary.grid_sizes[i]) }}</td>
                {% for norm in summary.norms %}
                <td class="mono">{% if i < norm.errors_per_grid|length %}{{ "%.4e"|format(norm.errors_per_grid[i]) }}{% if i > 0 and norm.errors_per_grid[i] %}<br><span style="color:{% if profile in ['oss','thesis'] %}#475569{% else %}#64748b{% endif %};font-size:0.85em;">&times;{{ "%.2f"|format(norm.errors_per_grid[i-1] / norm.errors_per_grid[i]) }}</span>{% endif %}{% else %}&mdash;{% endif %}</td>
                {% endfor %}
            </tr>
            {% endfor %}
        </table>
        <p style="color:{% if profile in ['oss','thesis'] %}#475569{% else %}#64748b{% endif %};">The small figure under each error is the convergence
        factor against the grid above it: how many times the error fell for one halving
        of h. Second order means 4, and reading that off the column is faster than
        checking whether a fitted exponent is believable.</p>
    </div>
    {% endif %}

    {# ---- Section 4: GCI Table ---- #}
    {% if summary.gci_table %}
    <div class="card">
        <h2>Grid Convergence Index (GCI)</h2>
        {% if profile == 'thesis' %}
        <p>
            {% set asymp_rows = summary.gci_table | selectattr("is_asymptotic") | list %}
            {% if asymp_rows|length == summary.gci_table|length %}
            All grid triplets indicate solutions within the asymptotic range of convergence (R &approx; 1). The GCI values represent reliable estimates of numerical uncertainty.
            {% elif asymp_rows|length == 0 %}
            None of the grid triplets exhibit convergence within the asymptotic range. The reported GCI values may under-predict or over-predict the true numerical error.
            {% else %}
            Some grid triplets are outside the asymptotic range of convergence. GCI values for those triplets may not be reliable estimators of numerical uncertainty.
            {% endif %}
        </p>
        {% endif %}
        <table>
            <tr>
                <th>Grid Triplet</th>
                <th>GCI (Fine)</th>
                <th>F<sub>s</sub></th>
                <th>R (Asymp.)</th>
                <th>R<sub>c</sub></th>
                <th>Conv. State</th>
                <th>In Asymp. Range</th>
            </tr>
            {% for row in summary.gci_table %}
            <tr>
                <td class="mono">{{ row.grid_triplet }}</td>
                <td class="mono">{{ "%.3e"|format(row.gci_fine) }}</td>
                <td>{{ "%.2f"|format(row.safety_factor) }}</td>
                <td>{% if row.asymptotic_ratio is not none %}{{ "%.4f"|format(row.asymptotic_ratio) }}{% else %}N/A{% endif %}</td>
                <td>{{ "%.4f"|format(row.convergence_condition_rc) }}</td>
                <td>{{ row.convergence_state }}</td>
                <td>{% if row.is_asymptotic %}<span class="text-ok">Yes</span>{% else %}<span class="text-warn">No</span>{% endif %}</td>
            </tr>
            {% endfor %}
        </table>
    </div>
    {% endif %}

    {# ---- Section 5: Convergence Plot ---- #}
    {% if plot_svg and profile in ['thesis', 'oss'] %}
    <div class="card plot-container">
        <h2>Convergence Log–Log Plot</h2>
        {{ plot_svg | safe }}
    </div>
    {% elif plot_b64 %}
    <div class="card plot-container">
        <h2>Convergence Log–Log Plot</h2>
        <img src="data:image/png;base64,{{ plot_b64 }}" alt="Convergence Plot">
    </div>
    {% endif %}
    {% endif %} {# profile != 'ci' #}

    {# ---- Section 6: Asymptotic Diagnostics ---- #}
    {% for norm in summary.norms %}
        {% if norm.convergence_state == 'oscillatory' %}
        <div class="alert-warning">
            <strong>Warning ({{ norm.norm_name }}):</strong> Convergence is oscillatory (R<sub>c</sub> &lt; 0). GCI estimates may be unreliable.
        </div>
        {% elif norm.convergence_state == 'divergent' %}
        <div class="alert-critical">
            <strong>Critical ({{ norm.norm_name }}):</strong> Study is <strong>divergent</strong> (|R<sub>c</sub>| &gt; 1). The discretization has failed to converge. Order and GCI values are meaningless.
        </div>
        {% endif %}
        {% if not norm.is_asymptotic and norm.asymptotic_ratio is not none %}
        <div class="alert-warning">
            <strong>Warning ({{ norm.norm_name }}):</strong> Solutions are outside the asymptotic range (|R &minus; 1| &gt; 0.1, R={{ "%.4f"|format(norm.asymptotic_ratio) }}). Order estimates and GCI are not reliable.
        </div>
        {% endif %}
    {% endfor %}

    {# ---- Section 7: MMS Diagnostics ---- #}
    {% if summary.mms_diagnostics and profile != 'ci' %}
    <div class="card">
        <h2>MMS Diagnostics</h2>
        <p><strong>Operator:</strong> <code>{{ summary.mms_diagnostics.operator_str }}</code></p>
        <p><strong>Manufactured Solution:</strong> <code>{{ summary.mms_diagnostics.solution_str }}</code></p>
        {% if summary.mms_diagnostics.vanished_terms %}
        <div class="alert-warning">
            <strong>Vanished Terms:</strong> The following operator terms are identically zero with the chosen solution and are therefore <em>not tested</em>:
            <ul>{% for t in summary.mms_diagnostics.vanished_terms %}<li><code>{{ t }}</code></li>{% endfor %}</ul>
        </div>
        {% else %}
        <div class="alert-info"><strong>All operator terms are exercised</strong> by the manufactured solution.</div>
        {% endif %}
        {% if not summary.mms_diagnostics.is_positive %}
        <div class="alert-warning">
            <strong>Positivity Warning:</strong> The manufactured solution is not strictly positive over the domain. Physical solvers requiring positive density/pressure/temperature may crash.
        </div>
        {% endif %}
    </div>
    {% endif %}

    {# ---- Section 8: Conservation Results ---- #}
    {% if summary.conservation_results %}
    <div class="card">
        <h2>Conservation Checks</h2>
        {% if profile == 'thesis' %}
        <p>
            {% set passed_cons = summary.conservation_results | selectattr("is_conserved") | list %}
            {% if passed_cons|length == summary.conservation_results|length %}
            All conservation checks passed within their specified tolerances. The method strictly conserves the evaluated quantities.
            {% elif passed_cons|length == 0 %}
            All conservation checks failed. The numerical scheme exhibits non-physical loss or gain of the evaluated quantities.
            {% else %}
            Some, but not all, conservation checks passed. Specifically, {{ passed_cons|length }} out of {{ summary.conservation_results|length }} quantities were conserved within tolerance.
            {% endif %}
        </p>
        {% endif %}
        <table>
            <tr><th>Quantity</th><th>Field</th><th>Case</th><th>Conserved</th><th>Final Imbalance</th><th>Tolerance</th><th>Departure Step</th></tr>
            {% for cr in summary.conservation_results %}
            <tr>
                <td><strong>{{ cr.quantity }}</strong></td>
                <td>{{ cr.field_name }}</td>
                <td class="mono">{{ cr.case_id or "&mdash;" }}</td>
                <td>{% if cr.is_conserved %}<span class="text-ok">Yes</span>{% else %}<span class="text-err">No</span>{% endif %}</td>
                <td class="mono">{{ "%.3e"|format(cr.final_imbalance) }}</td>
                <td class="mono">{{ "%.3e"|format(cr.tolerance) }}</td>
                <td>{% if cr.departure_step is not none %}{{ cr.departure_step }}{% else %}&mdash;{% endif %}</td>
            </tr>
            {% endfor %}
        </table>
        {% if profile != 'ci' %}
        {% for cr in summary.conservation_results %}
            {% if cr.quantity in cons_plots_svg and profile in ['thesis', 'oss'] %}
            <div class="plot-container" style="margin-top:20px;">
                <h3>Imbalance Time Series: {{ cr.quantity }}</h3>
                {{ cons_plots_svg[cr.quantity] | safe }}
            </div>
            {% elif cr.quantity in cons_plots_b64 %}
            <div class="plot-container" style="margin-top:20px;">
                <h3>Imbalance Time Series: {{ cr.quantity }}</h3>
                <img src="data:image/png;base64,{{ cons_plots_b64[cr.quantity] }}" alt="Conservation Plot — {{ cr.quantity }}">
            </div>
            {% endif %}
        {% endfor %}
        {% endif %}
    </div>
    {% endif %}

    {# ---- Section 9a: What produced these numbers ---- #}
    {% if summary.solver and profile != 'ci' %}
    <div class="card">
        <h2>Solver Provenance</h2>
        <table>
            <tr><th>Item</th><th>Value</th></tr>
            <tr><td>Executable</td><td class="mono">{{ summary.solver.executable }}</td></tr>
            {% if summary.solver.executable_sha256 %}
            <tr><td>Executable SHA-256</td><td class="mono">{{ summary.solver.executable_sha256 }}</td></tr>
            {% endif %}
            {% if summary.solver.source_tree %}
            <tr><td>Source tree</td><td class="mono">{{ summary.solver.source_tree }}</td></tr>
            {% endif %}
            {% if summary.solver.source_rev %}
            <tr><td>Source revision</td><td class="mono">{{ summary.solver.source_rev }}</td></tr>
            {% endif %}
        </table>
        {% if summary.solver.build_state %}
        <details{% if profile == 'working' %} open{% endif %}>
            <summary>Build state (whole tree, last configure &mdash; not per binary)</summary>
            <pre>{{ summary.solver.build_state }}</pre>
        </details>
        {% endif %}
        {% if summary.solver.input_rendered %}
        <details{% if profile == 'working' %} open{% endif %}>
            <summary>Rendered solver input (finest case)</summary>
            <pre>{{ summary.solver.input_rendered }}</pre>
        </details>
        {% endif %}
    </div>
    {% endif %}

    {# ---- Section 9b: What it cost ---- #}
    {% if summary.case_costs and profile != 'ci' %}
    <div class="card">
        <h2>Cost per Case</h2>
        <table>
            <tr>
                <th>Case</th><th>Refinement</th><th>Wall time</th>
                <th>Cycles</th><th>Zone-cycles/s</th>
            </tr>
            {% for c in summary.case_costs %}
            <tr>
                <td class="mono">{{ c.case_id }}</td>
                <td>{{ "%.4g"|format(c.refinement_value) }}</td>
                <td>{% if c.from_cache %}<span class="text-warn">cached</span>{% else %}{{ "%.1f s"|format(c.wall_time_s) }}{% endif %}</td>
                <td>{% if c.cycles is not none %}{{ "%.0f"|format(c.cycles) }}{% else %}&mdash;{% endif %}</td>
                <td class="mono">{% if c.zone_cycles_per_sec is not none %}{{ "%.3e"|format(c.zone_cycles_per_sec) }}{% else %}&mdash;{% endif %}</td>
            </tr>
            {% endfor %}
        </table>
    </div>
    {% endif %}

    {# ---- Section 10: Environment Provenance ---- #}
    {% if summary.environment and profile != 'ci' %}
    <div class="footer">
        <strong>vvkit</strong> {{ summary.environment.vvkit_version }} &middot;
        <strong>Platform:</strong> {{ summary.environment.platform }} &middot;
        <strong>Python:</strong> {{ summary.environment.python_version }} &middot;
        <strong>Generated:</strong> {{ summary.environment.timestamp }}
        <details{% if profile == 'working' %} open{% endif %}>
            <summary>Full Configuration</summary>
            <pre>{{ summary.environment.config_echo }}</pre>
        </details>
    </div>
    {% endif %}

    {% if profile == 'thesis' %}
    <div class="card">
        <h2>References</h2>
        <ul>
            <li>Roache, P. J. (1998). Verification and Validation in Computational Science and Engineering. Hermosa Publishers.</li>
            <li>Roache, P. J. (2002). Code Verification by the Method of Manufactured Solutions. Journal of Fluids Engineering, 124(1), 4&ndash;10. <a href="https://doi.org/10.1115/1.1436090">doi:10.1115/1.1436090</a></li>
            <li>ASME V&amp;V 20-2009. Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer.</li>
        </ul>
    </div>
    {% endif %}
</body>
</html>"""
