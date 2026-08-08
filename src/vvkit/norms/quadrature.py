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

"""Gauss-Legendre quadrature for computing cell-averaged reference values in 1D, 2D, and 3D."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.special import roots_legendre


def cell_average_1d(
    func: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    x_bounds: npt.NDArray[np.float64],  # shape (N, 2): [[x_min, x_max], ...]
    order: int = 5,
) -> npt.NDArray[np.float64]:
    """Compute cell average of 1D function over N intervals using Gauss-Legendre quadrature.

    Order >= 4 Gauss quadrature ensures exactness for polynomials up to degree 2*order - 1.
    Cites: PROJECT_SPEC.md Section 3.2.
    """
    nodes, weights = roots_legendre(order)
    x_min = x_bounds[:, 0]
    x_max = x_bounds[:, 1]
    dx = x_max - x_min
    mid = 0.5 * (x_min + x_max)
    half_dx = 0.5 * dx

    averages = np.zeros(len(x_bounds), dtype=np.float64)
    for xi, w in zip(nodes, weights, strict=True):
        x_pts = mid + half_dx * xi
        f_vals = func(x_pts)
        averages += w * f_vals

    averages *= 0.5
    return averages


def cell_average_nd(
    func: Callable[..., npt.NDArray[np.float64]],
    bounds_list: list[npt.NDArray[np.float64]],
    order: int = 5,
    coordinate_system: str = "cartesian",
) -> npt.NDArray[np.float64]:
    """Compute cell average of nD function over N intervals using tensor-product Gauss-Legendre quadrature.

    Args:
        func: Vectorized function taking ndim positional arguments.
        bounds_list: List of dimension bounds, each array of shape (N, 2).
        order: Gauss-Legendre quadrature order per dimension.
        coordinate_system: The coordinate system ("cartesian", "cylindrical", "spherical_polar").
    """
    import itertools

    ndim = len(bounds_list)
    if ndim == 0:
        raise ValueError("Must provide at least one dimension for quadrature.")

    n_cells = bounds_list[0].shape[0]
    nodes, weights = roots_legendre(order)

    mids = []
    half_dxs = []
    for bounds in bounds_list:
        mids.append(0.5 * (bounds[:, 0] + bounds[:, 1]))
        half_dxs.append(0.5 * (bounds[:, 1] - bounds[:, 0]))

    averages = np.zeros(n_cells, dtype=np.float64)
    volumes = np.zeros(n_cells, dtype=np.float64)

    for idx_tuple in itertools.product(range(order), repeat=ndim):
        w_prod = 1.0
        pts = []
        for d in range(ndim):
            i = idx_tuple[d]
            w_prod *= weights[i]
            pts.append(mids[d] + half_dxs[d] * nodes[i])

        if coordinate_system == "cartesian":
            J = 1.0
        elif coordinate_system == "cylindrical":
            J = pts[0]
        elif coordinate_system == "spherical_polar":
            if ndim >= 2:
                J = (pts[0] ** 2) * np.sin(pts[1])
            else:
                J = pts[0] ** 2
        else:
            raise ValueError(f"Unknown coordinate system: {coordinate_system}")

        f_vals = func(*pts)
        averages += w_prod * f_vals * J
        volumes += w_prod * J

    averages /= volumes
    return averages


def cell_bounds_from_domain(
    coord_values: npt.NDArray[np.float64],
    lo: float,
    hi: float,
) -> npt.NDArray[np.float64]:
    """Cell faces of a uniform grid along one coordinate, as an (N, 2) array.

    The faces are reconstructed from the declared domain and the number of distinct
    coordinate values, NOT from the reported cell coordinate plus or minus half a width.
    A finite-volume code is not obliged to report the arithmetic midpoint: Athena++
    reports the volume centroid, which in cylindrical r lies at m + h^2/(12 m). Taking
    that as a midpoint displaces every cell by O(h^2), which is the same order as the
    discretisation error a convergence study is trying to measure.

    Taking the count from the data also means a mesh that is not square in index space
    gets the right cell width along each coordinate.

    Args:
        coord_values: Cell coordinates along one axis; may repeat, and may be flattened
            from a multi-dimensional grid.
        lo: Lower bound of the domain along this coordinate.
        hi: Upper bound of the domain along this coordinate.
    """
    vals = np.asarray(coord_values, dtype=np.float64).ravel()
    n_c = len(np.unique(vals))
    faces = np.linspace(lo, hi, n_c + 1)
    idx = np.clip(np.searchsorted(faces, vals, side="right") - 1, 0, n_c - 1)
    return np.column_stack((faces[idx], faces[idx + 1]))


def reduce_over_coordinates(
    values: npt.NDArray[np.float64],
    measures: npt.NDArray[np.float64],
    coord_arrays: dict[str, npt.NDArray[np.float64]],
    reduce_over: list[str],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], dict[str, npt.NDArray[np.float64]]]:
    """Volume-weighted average of `values` over the named coordinates.

    Returns the reduced values, the summed measures of each group, and the surviving
    coordinates. Grouping is by the exact coordinate values of the axes that remain,
    which is what a structured mesh gives.

    An axisymmetric problem is normally judged on its radial profile. Comparing the full
    field cell by cell measures the discretisation error plus whatever azimuthal scatter
    the run has, and reports a lower order for the sum of the two. Neither view is wrong
    and they answer different questions, so which one a study is asking should be stated
    in the study rather than baked into the tool.
    """
    if not reduce_over:
        return values, measures, coord_arrays

    keep = [c for c in coord_arrays if c not in reduce_over]
    missing = [c for c in reduce_over if c not in coord_arrays]
    if missing:
        raise KeyError(
            f"cannot reduce over {missing}: the solver reported coordinates "
            f"{sorted(coord_arrays)}"
        )
    if not keep:
        raise ValueError(
            "reduce_over names every coordinate; that leaves a single number, which "
            "no convergence study can be built from"
        )

    key = np.stack([np.asarray(coord_arrays[c]).ravel() for c in keep], axis=1)
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    n_groups = int(inverse.max()) + 1

    weight = np.bincount(inverse, weights=measures, minlength=n_groups)
    weighted = np.bincount(inverse, weights=values * measures, minlength=n_groups)
    reduced = np.divide(weighted, weight, out=np.zeros_like(weighted),
                        where=weight > 0.0)

    coords_out = {
        c: np.bincount(inverse, weights=np.asarray(coord_arrays[c]).ravel() * measures,
                       minlength=n_groups) / weight
        for c in keep
    }
    return reduced, weight, coords_out


def compute_cell_volumes(
    bounds_list: list[npt.NDArray[np.float64]],
    order: int = 5,
    coordinate_system: str = "cartesian",
) -> npt.NDArray[np.float64]:
    """Compute exact cell volumes using tensor-product Gauss-Legendre quadrature.

    Args:
        bounds_list: List of dimension bounds, each array of shape (N, 2).
        order: Gauss-Legendre quadrature order per dimension.
        coordinate_system: The coordinate system ("cartesian", "cylindrical", "spherical_polar").
    """
    import itertools

    ndim = len(bounds_list)
    if ndim == 0:
        raise ValueError("Must provide at least one dimension for quadrature.")

    n_cells = bounds_list[0].shape[0]
    nodes, weights = roots_legendre(order)

    mids = []
    half_dxs = []
    for bounds in bounds_list:
        mids.append(0.5 * (bounds[:, 0] + bounds[:, 1]))
        half_dxs.append(0.5 * (bounds[:, 1] - bounds[:, 0]))

    volumes = np.zeros(n_cells, dtype=np.float64)

    for idx_tuple in itertools.product(range(order), repeat=ndim):
        w_prod = 1.0
        pts = []
        for d in range(ndim):
            i = idx_tuple[d]
            w_prod *= weights[i]
            pts.append(mids[d] + half_dxs[d] * nodes[i])

        if coordinate_system == "cartesian":
            J = 1.0
        elif coordinate_system == "cylindrical":
            J = pts[0]
        elif coordinate_system == "spherical_polar":
            if ndim >= 2:
                J = (pts[0] ** 2) * np.sin(pts[1])
            else:
                J = pts[0] ** 2
        else:
            raise ValueError(f"Unknown coordinate system: {coordinate_system}")

        volumes += w_prod * J

    mapping_factor = 1.0
    for half_dx in half_dxs:
        mapping_factor *= half_dx

    volumes *= mapping_factor
    return volumes

