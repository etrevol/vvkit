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

"""Pydantic configuration models for vvcase.yaml."""

import difflib
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class StrictModel(BaseModel):
    """Base for every config model: an unknown key is an error, not a shrug.

    Pydantic's default is to discard keys it does not recognise. For a configuration
    file that is the worst possible behaviour, because the whole point of the file is to
    say what to measure: a misspelled or misplaced key means the study silently measures
    something other than what was written down, and the run still reports a confident
    number. This repository shipped an example with a `solver.output:` block that is not
    in the schema and was swallowed without a word.
    """

    model_config = ConfigDict(extra="forbid")


class ReaderConfig(StrictModel):
    type: str
    file: str = "solution.npz"
    fields: dict[str, str] = Field(default_factory=dict)
    coords: dict[str, str] = Field(default_factory=dict)


class SolverConfig(StrictModel):
    type: str = "command"
    command: list[str] = Field(default_factory=list)
    template: str | None = None
    reader: ReaderConfig | None = None
    timeout_s: float = 600.0
    plugin_args: dict[str, Any] = Field(default_factory=dict)


class MMSConfig(StrictModel):
    operator: str | dict[str, str]
    solution: str | dict[str, str]
    symbols: dict[str, float] = Field(default_factory=dict)
    #: Solution component names the positivity check should skip. Default (empty) checks
    #: every component, unchanged from before this field existed. A system of equations
    #: routinely has signed components -- a velocity, a momentum flux -- and checking
    #: them for positivity produces a warning that is wrong every time it fires, which is
    #: the same as no warning at all: nobody keeps reading a check they've learned to
    #: ignore. Naming the signed ones here keeps the check meaningful for the ones that
    #: actually need to stay positive, like a density or a pressure.
    positivity_exclude: list[str] = Field(default_factory=list)
    domain: dict[str, list[float]] = Field(default_factory=dict)


class RefinementConfig(StrictModel):
    parameter: str
    values: list[float]


class StudyConfig(StrictModel):
    type: Literal["spatial", "temporal"] = "spatial"
    refinement: RefinementConfig
    user_params: dict[str, Any] = Field(default_factory=dict)
    reference: Literal["cell_average", "point_value"] = "cell_average"
    quadrature_order: int = 5
    coordinate_system: Literal["cartesian", "cylindrical", "spherical_polar"] = "cartesian"
    norms: list[str] = Field(default_factory=lambda: ["L1", "L2", "Linf"])
    exclude_boundary_cells: int = 0
    #: Coordinates to average out, volume-weighted, before the norms are taken.
    #: An axisymmetric problem is usually judged on its radial profile: comparing the
    #: full 2D field cell by cell measures the same physics plus the azimuthal scatter,
    #: and reports a lower order for it. Both are legitimate; they are different
    #: questions, and a study should be able to say which one it is asking.
    reduce_over: list[str] = Field(default_factory=list)
    expected_order: float = 2.0
    order_tolerance: float = 0.2
    #: How `order_tolerance` is read. `symmetric` (the default, and what every config
    #: written before this field existed gets) fails an order that overshoots the
    #: expectation as readily as one that undershoots. `min_order` treats the
    #: expectation as a floor, so a scheme converging faster than promised passes.
    #: Not the default on purpose: overshoot is sometimes the interesting signal.
    tolerance_mode: Literal["symmetric", "min_order"] = "symmetric"


class ConservationCheckConfig(StrictModel):
    #: Human-readable name, used in the report.
    quantity: str
    #: Column of the solver's time series holding Q(t). This is the real check: a budget
    #: either closes over time or it does not, and one snapshot cannot tell accretion
    #: from a boundary leak.
    history: str | None = None
    #: Columns holding the inflow and outflow RATES. They are integrated against the
    #: time column, so what belongs here is a rate in units of Q per unit time.
    flux_in: str | None = None
    flux_out: str | None = None
    #: Time column, used to integrate the fluxes.
    time: str = "time"
    #: Multiplies the integrated flux, for when the flux and the quantity are not
    #: expressed in the same units. A solver may well report a total in one system and
    #: a rate in another -- Athena++ problem generators commonly scale a mass to solar
    #: masses and an accretion rate to solar masses per YEAR while time stays in code
    #: units -- and then a budget cannot close until the two are reconciled.
    flux_scale: float = 1.0
    #: Solution field, for the weaker single-snapshot comparison when there is no
    #: time series to work with.
    field: str | None = None
    #: roundoff: factor * n_steps * eps, the tightest defensible bound.
    #: absolute:  factor, taken literally.
    #: relative:  factor * |Q(t0)|.
    tolerance_mode: Literal["roundoff", "absolute", "relative"] = "roundoff"
    factor: float = 100.0


class ChecksConfig(StrictModel):
    conservation: list[ConservationCheckConfig] = Field(default_factory=list)


class ReportConfig(StrictModel):
    formats: list[str] = Field(default_factory=lambda: ["html", "json", "junit"])
    output_dir: str = "reports"
    #: Who the HTML is being written for. The same study answers to several audiences
    #: and they do not want the same page: a supervisor wants something that survives
    #: being printed, CI wants the machine formats and a stub, and the person running
    #: the sweep wants every diagnostic open by default. One study, one run, different
    #: renderings -- not four forks of the report.
    #:
    #:   working  dense, dark, every diagnostic expanded (the default)
    #:   thesis   light and print-safe, prose interpretation, citations
    #:   oss      self-explanatory: every metric says what it means
    #:   ci       minimal HTML; JSON and JUnit carry the weight
    profile: Literal["working", "thesis", "oss", "ci"] = "working"


class VVCaseConfig(StrictModel):
    version: int = 1
    name: str
    solver: SolverConfig
    mms: MMSConfig
    study: StudyConfig
    checks: ChecksConfig = Field(default_factory=ChecksConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)


class ConfigError(ValueError):
    """A configuration file that cannot be trusted to mean what it says."""


def _model_at(loc: tuple[Any, ...]) -> type[BaseModel] | None:
    """Walk the schema to the model that owns `loc`, so its field names can be offered."""
    model: type[BaseModel] | None = VVCaseConfig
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


def load_config(path: Path | str) -> VVCaseConfig:
    """Load and validate a vvcase configuration file."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level, got {type(data).__name__}.")

    try:
        return VVCaseConfig.model_validate(data)
    except ValidationError as exc:
        lines = [f"{path} is not a valid vvcase file:"]
        for err in exc.errors():
            where = ".".join(str(p) for p in err["loc"][:-1]) or "<top level>"
            key = str(err["loc"][-1]) if err["loc"] else "?"
            if err["type"] == "extra_forbidden":
                owner = _model_at(err["loc"][:-1])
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
