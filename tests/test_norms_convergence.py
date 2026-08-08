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

import numpy as np
import pytest

from vvkit.convergence import (
    ConvergenceState,
    compute_gci,
    compute_least_squares_order,
    compute_pairwise_order,
    compute_roache_order,
)
from vvkit.norms import cell_average_1d, compute_l1_norm, compute_l2_norm, compute_linf_norm


def test_norms_uniform() -> None:
    errors = np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float64)
    assert compute_l1_norm(errors) == 2.5
    assert compute_l2_norm(errors) == pytest.approx(np.sqrt(7.5))
    assert compute_linf_norm(errors) == 4.0
    assert compute_linf_norm(np.array([], dtype=np.float64)) == 0.0


def test_norms_weighted() -> None:
    errors = np.array([1.0, 3.0], dtype=np.float64)
    weights = np.array([1.0, 3.0], dtype=np.float64)
    assert compute_l1_norm(errors, weights) == 2.5
    assert compute_l2_norm(errors, weights) == pytest.approx(np.sqrt((1 + 27) / 4.0))

    with pytest.raises(ValueError, match="Total cell measure/weight cannot be zero."):
        compute_l1_norm(errors, np.array([0.0, 0.0], dtype=np.float64))

    with pytest.raises(ValueError, match="Total cell measure/weight cannot be zero."):
        compute_l2_norm(errors, np.array([0.0, 0.0], dtype=np.float64))


def test_cell_average_1d() -> None:
    bounds = np.array([[0.0, 2.0]], dtype=np.float64)
    avg = cell_average_1d(lambda x: x**2, bounds, order=5)
    assert avg[0] == pytest.approx(4.0 / 3.0, abs=1e-12)


def test_synthetic_order_recovery() -> None:
    for p_exact in [1.0, 1.5, 2.0, 3.0, 4.0]:
        h_vals = np.array([0.1, 0.05, 0.025, 0.0125], dtype=np.float64)
        c = 2.5
        errors = c * (h_vals**p_exact)

        p_pair = compute_pairwise_order(errors[0], errors[1], r=2.0)
        assert p_pair == pytest.approx(p_exact, abs=1e-10)

        ls_res = compute_least_squares_order(h_vals, errors)
        assert ls_res.order == pytest.approx(p_exact, abs=1e-10)
        assert ls_res.r_squared == pytest.approx(1.0, abs=1e-10)

    with pytest.raises(ValueError, match="Errors must be positive"):
        compute_pairwise_order(0.0, 0.1, 2.0)

    with pytest.raises(ValueError, match="Refinement ratio r"):
        compute_pairwise_order(0.2, 0.1, 1.0)

    with pytest.raises(ValueError, match="At least 3 grid data points"):
        compute_least_squares_order(np.array([0.1, 0.05]), np.array([0.1, 0.05]))

    with pytest.raises(ValueError, match="same length"):
        compute_least_squares_order(np.array([0.1, 0.05, 0.025]), np.array([0.1, 0.05]))


def test_roache_order() -> None:
    p_exact = 2.0
    h1, h2, h3 = 0.01, 0.02, 0.05
    f1 = 1.0 + 0.5 * (h1**p_exact)
    f2 = 1.0 + 0.5 * (h2**p_exact)
    f3 = 1.0 + 0.5 * (h3**p_exact)

    p_roache = compute_roache_order(f1, f2, f3, h1, h2, h3, expected_order=2.0)
    assert p_roache == pytest.approx(p_exact, abs=1e-6)

    with pytest.raises(ValueError, match="Solution differences are zero"):
        compute_roache_order(1.0, 1.0, 1.0, h1, h2, h3)

    with pytest.raises(RuntimeError, match="Roache fixed-point iteration did not converge"):
        # Force non-convergence by passing bad parameters with low max_iter
        compute_roache_order(1.0, 2.0, 2.1, 0.01, 0.02, 0.05, expected_order=100.0, max_iter=1)


def test_gci_diagnostics() -> None:
    # Monotonic
    h1, h2, h3 = 0.01, 0.02, 0.04
    f1 = 1.0 + 0.1 * (h1**2)
    f2 = 1.0 + 0.1 * (h2**2)
    f3 = 1.0 + 0.1 * (h3**2)

    res = compute_gci(f1, f2, f3, r21=2.0, r32=2.0, p=2.0)
    assert res.convergence_state == ConvergenceState.MONOTONIC
    assert res.safety_factor == 1.25
    assert res.is_asymptotic is True

    # Oscillatory: e21/e32 < 0 and |e21/e32| < 1
    res_osc = compute_gci(1.0, 0.95, 1.1, r21=2.0, r32=2.0, p=2.0)
    assert res_osc.convergence_state == ConvergenceState.OSCILLATORY

    # Divergent: |e21/e32| >= 1
    res_div = compute_gci(1.0, 3.0, 1.1, r21=2.0, r32=2.0, p=2.0)
    assert res_div.convergence_state == ConvergenceState.DIVERGENT

    # 2 grids case
    res_2g = compute_gci(1.0, 1.05)
    assert res_2g.safety_factor == 3.0
    assert res_2g.asymptotic_ratio is None


def test_gci_q_scale_normalisation() -> None:
    """e21 must be normalised by the field's own scale, not by max(|f1|, 1.0).

    A quantity whose values are all small makes the default fall back to 1.0, which
    silently reports the ABSOLUTE error as if it were relative. Two studies identical up
    to a unit change must produce the same GCI.
    """
    f1, f2, f3 = 1.0e-6, 1.05e-6, 1.20e-6
    span = 2.0e-6

    res = compute_gci(f1, f2, f3, r21=2.0, r32=2.0, p=2.0, q_scale=span)
    assert res.q_scale == span

    # Rescaling the quantity and its scale together leaves the GCI invariant.
    k = 1.0e9
    res_scaled = compute_gci(k * f1, k * f2, k * f3, r21=2.0, r32=2.0, p=2.0,
                             q_scale=k * span)
    assert res_scaled.gci_fine == pytest.approx(res.gci_fine, rel=1e-12)

    # Without q_scale the fallback is max(|f1|, 1.0) = 1.0 here, so the same physical
    # study reports a GCI smaller by exactly the ratio of the two normalisations.
    res_default = compute_gci(f1, f2, f3, r21=2.0, r32=2.0, p=2.0)
    assert res_default.q_scale == 1.0
    assert res_default.gci_fine == pytest.approx(res.gci_fine * span, rel=1e-12)


@pytest.mark.parametrize("expected_p", [1.0, 1.5, 3.0, 4.0])
def test_order_recovery_multiple_orders(expected_p: float) -> None:
    """Verify order recovery for various p values (spec §M1 acceptance)."""
    C = 0.5
    h_values = np.array([1/8, 1/16, 1/32, 1/64, 1/128], dtype=np.float64)
    errors = C * h_values ** expected_p
    fit = compute_least_squares_order(h_values, errors)
    assert abs(fit.order - expected_p) < 1e-10, f"Expected p={expected_p}, got {fit.order}"


def test_oscillatory_convergence_test() -> None:
    # e21 = -0.1, e32 = 0.2 -> e21/e32 = -0.5
    res = compute_gci(1.0, 0.9, 1.1, r21=2.0, r32=2.0, p=2.0)
    assert res.convergence_state == ConvergenceState.OSCILLATORY


def test_divergent_sequence_test() -> None:
    # e21 = 0.2, e32 = 0.1 -> e21/e32 = 2.0
    res = compute_gci(1.0, 1.2, 1.1, r21=2.0, r32=2.0, p=2.0)
    assert res.convergence_state == ConvergenceState.DIVERGENT


def test_roundoff_floor_detection() -> None:
    """U-shaped error: decreasing then increasing (spec §M1 acceptance)."""
    from vvkit.convergence.diagnostics import detect_roundoff_floor
    errors = np.array([1e-2, 1e-3, 1e-4, 1e-5, 2e-5, 5e-5], dtype=np.float64)
    min_idx = detect_roundoff_floor(errors)
    assert min_idx == 3, f"Expected minimum at index 3, got {min_idx}"


def test_gci_computation_hand_calculated() -> None:
    # f1=1.0, f2=1.2, f3=2.0
    # e21 = 0.2, e32 = 0.8
    # r=2, p=2 -> r^p - 1 = 3
    # GCI_fine = Fs * |e21| / (r^p - 1) = 1.25 * 0.2 / 3 = 0.08333333333333333
    res = compute_gci(1.0, 1.2, 2.0, r21=2.0, r32=2.0, p=2.0)
    assert res.convergence_state == ConvergenceState.MONOTONIC
    assert res.is_asymptotic is True
    assert abs(res.gci_fine - (1.25 * 0.2 / 3.0)) < 1e-10


def test_cell_bounds_from_volume_centroid() -> None:
    """Bounds must come from the domain, not from the reported coordinate +/- h/2.

    Athena++ reports the VOLUME CENTROID of a cylindrical cell, which sits at
    m + h^2/(12 m), not at the arithmetic midpoint m. Treating it as a midpoint
    displaces every cell by O(h^2) -- the same order as the error being measured.
    """
    from vvkit.norms.quadrature import cell_bounds_from_domain, compute_cell_volumes

    lo, hi, n = 0.35, 5.55, 64
    faces = np.linspace(lo, hi, n + 1)
    r_m, r_p = faces[:-1], faces[1:]
    h = (hi - lo) / n

    # Athena++'s cylindrical x1v: (2/3)(r_p^3 - r_m^3)/(r_p^2 - r_m^2).
    centroids = (2.0 / 3.0) * (r_p**3 - r_m**3) / (r_p**2 - r_m**2)
    midpoints = 0.5 * (r_m + r_p)
    # The offset is real but small, so a wrong reading is easy to miss.
    assert np.all(centroids > midpoints)
    assert np.allclose(centroids - midpoints, h**2 / (12.0 * midpoints), rtol=1e-6)

    bounds = cell_bounds_from_domain(centroids, lo, hi)
    assert np.allclose(bounds[:, 0], r_m, rtol=0, atol=1e-14)
    assert np.allclose(bounds[:, 1], r_p, rtol=0, atol=1e-14)

    # Recovered exactly, the cell volumes are the solver's own: (r_p^2 - r_m^2)/2.
    vols = compute_cell_volumes([bounds], order=5, coordinate_system="cylindrical")
    assert np.allclose(vols, 0.5 * (r_p**2 - r_m**2), rtol=1e-14)

    # Reading the centroid as a midpoint gets the volumes wrong at O(h^2).
    naive = np.column_stack((centroids - h / 2.0, centroids + h / 2.0))
    naive_vols = compute_cell_volumes([naive], order=5, coordinate_system="cylindrical")
    assert not np.allclose(naive_vols, vols, rtol=1e-12)


def test_cell_bounds_on_a_non_square_mesh() -> None:
    """Each coordinate's cell count comes from the data, so nx2 != nx1 is handled."""
    from vvkit.norms.quadrature import cell_bounds_from_domain

    nx1, nx2 = 4, 8
    x = np.linspace(0.5, 2.5, nx1 + 1)[:-1] + (2.0 / nx1) / 2.0
    y = np.linspace(0.0, 1.0, nx2 + 1)[:-1] + (1.0 / nx2) / 2.0
    xf = np.repeat(x, nx2)
    yf = np.tile(y, nx1)

    bx = cell_bounds_from_domain(xf, 0.5, 2.5)
    by = cell_bounds_from_domain(yf, 0.0, 1.0)
    assert np.allclose(bx[:, 1] - bx[:, 0], 2.0 / nx1)
    assert np.allclose(by[:, 1] - by[:, 0], 1.0 / nx2)


def test_error_series_diagnosis_names_the_right_cause() -> None:
    """Four shapes look alike to an arg-min and mean four different things."""
    from vvkit.convergence.diagnostics import diagnose_error_series

    # Still falling on the finest grid: nothing to exclude.
    d = diagnose_error_series(np.array([1e-2, 1e-3, 1e-4, 1e-5]))
    assert d.kind == "converging"
    assert d.last_usable_index == 3

    # A genuine round-off floor: falls, then turns up at the fine end.
    d = diagnose_error_series(np.array([1e-2, 1e-3, 1e-4, 1e-5, 2e-5, 5e-5]))
    assert d.kind == "roundoff_floor"
    assert d.last_usable_index == 3

    # Measured on a real accretion-torus study: the minimum is the COARSEST grid, where
    # round-off cannot be the limit. Taking arg-min discarded three grids of four and
    # announced a round-off floor at the coarse end.
    d = diagnose_error_series(np.array([6.5696e-04, 1.1530e-03, 8.4168e-04, 8.2015e-04]))
    assert d.kind == "not_converging"
    assert d.last_usable_index == 3, "no grid may be discarded when none is better"
    assert "COARSEST" in d.detail

    # Falls and then flattens: a limit set by the problem, not by the arithmetic.
    d = diagnose_error_series(np.array([1e-2, 1e-3, 1e-4, 1.02e-4, 1.01e-4]))
    assert d.kind == "plateau"
    assert d.last_usable_index == 4, "a plateau is not grounds for discarding grids"

    # An upturn so early that cutting would leave too few points to fit.
    d = diagnose_error_series(np.array([1e-4, 1e-6, 1e-3, 1e-2]))
    assert d.kind == "roundoff_floor"
    assert d.last_usable_index == 3
    assert "fewer than" in d.detail


def test_reduce_over_coordinates_is_volume_weighted() -> None:
    """Averaging out a coordinate must weight by cell measure, not by cell count."""
    from vvkit.norms.quadrature import reduce_over_coordinates

    # Two radii, three azimuths. The measures differ so an unweighted mean would differ
    # from the right answer, which is what makes this worth asserting.
    x = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    y = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
    values = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    measures = np.array([1.0, 1.0, 2.0, 1.0, 1.0, 2.0])

    reduced, weight, coords = reduce_over_coordinates(
        values, measures, {"x": x, "y": y}, ["y"]
    )

    assert list(coords) == ["x"]
    assert np.allclose(coords["x"], [1.0, 2.0])
    assert np.allclose(weight, [4.0, 4.0])
    assert np.allclose(reduced, [(1 + 2 + 6) / 4, (10 + 20 + 60) / 4])

    # Nothing to reduce leaves everything untouched.
    same, m2, c2 = reduce_over_coordinates(values, measures, {"x": x, "y": y}, [])
    assert same is values and m2 is measures

    with pytest.raises(KeyError, match="cannot reduce over"):
        reduce_over_coordinates(values, measures, {"x": x, "y": y}, ["z"])

    with pytest.raises(ValueError, match="every coordinate"):
        reduce_over_coordinates(values, measures, {"x": x, "y": y}, ["x", "y"])
