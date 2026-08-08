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

"""Diagnostics for round-off floor detection and asymptotic validity."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

#: Kinds of behaviour an error-vs-grid series can show.
SeriesKind = Literal["converging", "roundoff_floor", "plateau", "not_converging"]

#: A finer grid whose error is no lower than the best so far, by less than this factor,
#: is flat rather than rising. Below it there is nothing to attribute to arithmetic.
RISE_FACTOR = 1.1

#: Never cut a series below the number of points a least-squares fit needs.
MIN_POINTS = 3


@dataclass
class SeriesDiagnosis:
    """What an error series is doing, and how much of it can be fitted."""

    kind: SeriesKind
    #: Index of the last grid still on the convergent trend; points after it, if any,
    #: are excluded from the fit and the GCI.
    last_usable_index: int
    #: Human-readable statement of what was found, for the report.
    detail: str


def diagnose_error_series(errors: npt.NDArray[np.float64]) -> SeriesDiagnosis:
    """Classify an error-vs-grid series and say how much of it is fittable.

    A round-off floor is a TRAILING upturn: the error falls with refinement and then
    rises again as the finest grids reach the limits of the arithmetic. Three other
    shapes look superficially similar and mean entirely different things, and calling
    any of them a round-off floor sends the reader after the wrong cause:

    - the series never falls at all -- the quantity is not converging;
    - it falls and then flattens -- a floor set by something in the problem (a boundary,
      a limiter, a diagnostic threshold), which refinement will not remove;
    - it wobbles by a few percent -- noise, not a floor.

    This matters concretely: measuring the alpha-viscosity coefficient of an accretion
    torus produced the Linf series [6.6e-4, 1.2e-3, 8.4e-4, 8.2e-4], whose minimum is
    the COARSEST grid. Taking the arg-min as a round-off floor discarded three grids of
    four and announced a round-off floor at grid 64, where round-off cannot possibly be
    the limit. The real finding -- that the worst-cell error stops improving -- was
    hidden behind the wrong name.
    """
    n = len(errors)
    if n == 0:
        return SeriesDiagnosis("not_converging", 0, "empty error series")

    errors = np.asarray(errors, dtype=np.float64)
    idx = int(np.argmin(errors))

    if idx == n - 1:
        return SeriesDiagnosis(
            "converging", idx, "error still decreasing on the finest grid"
        )

    if idx == 0 and n > 1:
        return SeriesDiagnosis(
            "not_converging", n - 1,
            f"error is lowest on the COARSEST grid ({errors[0]:.3e}) and never improves; "
            f"this is not a round-off floor and refinement is not helping",
        )

    tail_max = float(np.max(errors[idx + 1:]))
    if tail_max < RISE_FACTOR * float(errors[idx]):
        return SeriesDiagnosis(
            "plateau", n - 1,
            f"error stops improving past {errors[idx]:.3e} but does not rise; the limit "
            f"is set by the problem, not by the arithmetic, so no grids are excluded",
        )

    if idx + 1 < MIN_POINTS:
        return SeriesDiagnosis(
            "roundoff_floor", n - 1,
            f"error turns upward after {errors[idx]:.3e}, but excluding the finer grids "
            f"would leave {idx + 1} point(s), fewer than the {MIN_POINTS} a fit needs; "
            f"keeping them all and reporting the fit as unreliable",
        )

    return SeriesDiagnosis(
        "roundoff_floor", idx,
        f"error turns upward after {errors[idx]:.3e}; excluding "
        f"{n - idx - 1} finer grid(s) from the fit and the GCI",
    )


def detect_roundoff_floor(errors: npt.NDArray[np.float64]) -> int:
    """Index of the last grid still on the convergent trend.

    Thin wrapper over :func:`diagnose_error_series`; prefer that where the reason
    matters, which is anywhere the result is shown to a person.
    """
    return diagnose_error_series(errors).last_usable_index
