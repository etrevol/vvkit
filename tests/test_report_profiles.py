import pytest
import numpy as np
from pathlib import Path
from vvkit.report.emitters import emit_html_report, StudyResultSummary, NormResultSummary, ConservationResultSummary
from vvkit.report.plots import generate_convergence_plot, generate_conservation_plot

def test_profiles_render(tmp_path):
    # Dummy data
    norm = NormResultSummary(
        norm_name="L2",
        observed_order=2.0,
        expected_order=2.0,
        std_err=0.01,
        r_squared=0.99,
        order_passed=True,
        gci_fine=0.001,
        asymptotic_ratio=1.01,
        is_asymptotic=True,
        convergence_state="monotonic",
        field_name="density"
    )
    cons = ConservationResultSummary(
        quantity="mass",
        field_name="density",
        is_conserved=True,
        final_imbalance=1e-10,
        departure_step=None,
        tolerance=1e-8,
        case_id="case0"
    )
    summary = StudyResultSummary(
        name="Test Study",
        norms=[norm],
        conservation_results=[cons],
        passed=True
    )
    
    # Test all 4 profiles
    profiles = ["working", "thesis", "oss", "ci"]
    for prof in profiles:
        out = tmp_path / f"report_{prof}.html"
        emit_html_report(summary, out, profile=prof)
        assert out.exists()

def test_thesis_profile(tmp_path):
    summary = StudyResultSummary(name="T", norms=[], passed=True)
    out = tmp_path / "thesis.html"
    emit_html_report(summary, out, profile="thesis")
    html = out.read_text(encoding="utf-8")
    assert "@media print" in html
    assert "background: #0f172a" not in html

def test_oss_profile(tmp_path):
    summary = StudyResultSummary(name="T", norms=[], passed=True)
    out = tmp_path / "oss.html"
    emit_html_report(summary, out, profile="oss")
    html = out.read_text(encoding="utf-8")
    assert "prefers-color-scheme" in html
    # The banner will only be inlined if it actually exists in design/assets.
    # The test environment has the design/assets directory because it's in the repo.
    # We should verify it contains an SVG if it exists.
    assert "<svg" in html or "banner.svg" in html or "xmlns" in html

def test_ci_profile(tmp_path):
    norm = NormResultSummary(
        norm_name="L2", observed_order=2.0, expected_order=2.0, std_err=0.01,
        r_squared=0.99, order_passed=True, gci_fine=0.001, asymptotic_ratio=1.01,
        is_asymptotic=True, convergence_state="monotonic"
    )
    # Add dummy plot images so we can test that they are NOT inlined
    dummy_plot = tmp_path / "plot.png"
    dummy_plot.write_bytes(b"dummy png content")
    
    summary = StudyResultSummary(
        name="T", norms=[norm], passed=True, plot_image_path=dummy_plot
    )
    out = tmp_path / "ci.html"
    emit_html_report(summary, out, profile="ci")
    html = out.read_text(encoding="utf-8")
    
    assert "PASSED" in html
    assert "Convergence Metrics" in html
    assert "data:image/png" not in html
    
def test_svg_sibling_convergence_plot(tmp_path):
    out = tmp_path / "conv.png"
    generate_convergence_plot(
        h_values=np.array([0.1, 0.05, 0.025]),
        errors_by_norm={"L2": np.array([0.1, 0.025, 0.00625])},
        fitted_slopes={"L2": 2.0},
        expected_slope=2.0,
        output_path=out
    )
    assert out.exists()
    assert out.with_suffix(".svg").exists()

def test_svg_sibling_conservation_plot(tmp_path):
    out = tmp_path / "cons.png"
    generate_conservation_plot(
        imbalance_series=np.array([1e-10, 2e-10, 3e-10]),
        tolerance=1e-8,
        departure_step=None,
        output_path=out
    )
    assert out.exists()
    assert out.with_suffix(".svg").exists()
