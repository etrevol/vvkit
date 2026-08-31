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

"""Runner data models and solver adapter Protocol definition."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt


@dataclass
class CaseSpec:
    case_id: str
    refinement_parameter: str  # e.g., 'n_cells' or 'dt'
    refinement_value: float
    mms_source: Any | None = None
    user_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class SolverResult:
    case_id: str
    solution_fields: dict[str, npt.NDArray[np.float64]]
    coordinates: dict[str, npt.NDArray[np.float64]]
    cell_measures: npt.NDArray[np.float64] | None = None
    wall_time: float = 0.0
    exit_status: int = 0
    stdout_path: Path | None = None
    stderr_path: Path | None = None
    #: Time series produced by the solver, one array per column, all the same length.
    #: A snapshot cannot show a budget closing or a quantity drifting, so anything a
    #: study needs to follow over time -- conserved totals, boundary fluxes, diagnostic
    #: counters -- arrives here rather than in solution_fields.
    history: dict[str, npt.NDArray[np.float64]] = field(default_factory=dict)
    #: Whatever identifies the run to someone trying to reproduce it a year later --
    #: which binary, built from which source, how many cycles it took. vvkit stays
    #: solver-agnostic by never interpreting these keys; the adapter names them and the
    #: report prints them. Without this a study records its numbers and nothing about
    #: what produced them.
    metadata: dict[str, Any] = field(default_factory=dict)


class SolverAdapter(Protocol):
    def run(self, case: CaseSpec, workdir: Path) -> SolverResult:
        ...
