import pytest
from pydantic import ValidationError

from vvkit.config import StudyConfig, RefinementConfig, load_config, ConfigError
from vvkit.api import _order_passes

def test_default_is_symmetric():
    """A config with no tolerance_mode behaves identically to one with symmetric."""
    ref = RefinementConfig(parameter="x", values=[1, 2, 3])
    config_default = StudyConfig(refinement=ref)
    config_explicit = StudyConfig(refinement=ref, tolerance_mode="symmetric")
    
    assert config_default.tolerance_mode == "symmetric"
    
    # Check the pure function behaves the same for both
    orders = [1.0, 1.8, 2.0, 2.2, 3.0]
    for obs in orders:
        ans1 = _order_passes(obs, config_default.expected_order, config_default.order_tolerance, config_default.tolerance_mode)
        ans2 = _order_passes(obs, config_explicit.expected_order, config_explicit.order_tolerance, config_explicit.tolerance_mode)
        assert ans1 == ans2

def test_min_order_behavior():
    """min_order passes an overshoot but fails an undershoot that symmetric would fail."""
    expected = 2.0
    tolerance = 0.2
    
    # 1.0 above expected (3.0): symmetric fails, min_order passes
    assert not _order_passes(3.0, expected, tolerance, "symmetric")
    assert _order_passes(3.0, expected, tolerance, "min_order")
    
    # 1.0 below expected (1.0): both fail
    assert not _order_passes(1.0, expected, tolerance, "symmetric")
    assert not _order_passes(1.0, expected, tolerance, "min_order")
    
    # right at the floor (1.8): both pass
    assert _order_passes(1.8, expected, tolerance, "symmetric")
    assert _order_passes(1.8, expected, tolerance, "min_order")

def test_unknown_tolerance_mode_rejected(tmp_path):
    """An unknown tolerance_mode value is rejected by config loading."""
    config_text = """
name: test
version: 1
solver:
  type: command
mms:
  operator: "L"
  solution: "x"
study:
  refinement:
    parameter: N
    values: [10, 20, 30]
  tolerance_mode: unknown_mode
"""
    f = tmp_path / "vvcase.yaml"
    f.write_text(config_text)
    
    with pytest.raises(ConfigError) as exc:
        load_config(f)
    
    # Verify the error string shows it was rejected by Literal validation
    assert "study.tolerance_mode: Input should be 'symmetric' or 'min_order'" in str(exc.value)
