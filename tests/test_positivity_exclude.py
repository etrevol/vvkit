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

"""The positivity check reads mms.solution, by the names the solution actually uses.

The first version of this file built its operator dict with the SAME keys as its
solution dict, which is the one arrangement where the old implementation worked. It
passed, and it proved nothing: every real system study here names the operator after the
conserved quantities (dens, mom1, mom2, etot) and the solution after the primitives
(rho, press, vel1, vel2), and under those names the old lookup missed every field and
silently sampled the constant 0 instead.
"""
from vvkit.mms.dsl import parse_mms_problem
from vvkit.mms.preset import check_solution_positivity

# The shape every Athena++ study in this project uses: operator keyed by conserved
# quantity, solution keyed by primitive. The two name sets are disjoint.
EULER_OPERATOR = {
    "dens": "Derivative(rho(x,y), x) + Derivative(rho(x,y)*vel1(x,y), y)",
    "mom1": "Derivative(rho(x,y)*vel1(x,y), x) + Derivative(press(x,y), y)",
}
EULER_SOLUTION = {
    "rho": "2.0 + 0.5*sin(x)*cos(y)",
    "press": "3.0 + 0.4*cos(x)*cos(y)",
    "vel1": "0.2*cos(x)*sin(y)",
}
DOMAIN = {"x": [1.0, 3.0], "y": [0.0, 6.283185307179586]}


def test_signed_velocity_is_excluded_by_name():
    # vel1 changes sign by construction; unexcluded it fails the check, as it should.
    assert check_solution_positivity(EULER_SOLUTION, {}, DOMAIN) is False
    # Named, it is skipped, and the fields that must stay positive still decide.
    assert check_solution_positivity(EULER_SOLUTION, {}, DOMAIN, exclude={"vel1"}) is True


def test_a_genuinely_negative_density_still_fails_when_a_velocity_is_excluded():
    """Excluding the velocity must not amount to disabling the check."""
    broken = dict(EULER_SOLUTION, rho="0.5 - sin(x)*cos(y)")  # dips below zero
    assert check_solution_positivity(broken, {}, DOMAIN, exclude={"vel1"}) is False


def test_operator_and_solution_may_name_their_parts_differently():
    """The regression this file exists for.

    parse_mms_problem keys its problems by the operator's names and looks the
    manufactured solution up in a dict keyed by the solution's names, defaulting to 0 on
    a miss. Confirm that is still what it does -- so that if it is ever fixed at the
    source, this test says so rather than quietly passing for a new reason.
    """
    import sympy as sp

    probs = parse_mms_problem(EULER_OPERATOR, EULER_SOLUTION, {}, DOMAIN)
    assert set(probs) == {"dens", "mom1"}
    assert all(p.manufactured_sol == sp.Integer(0) for p in probs.values())

    # And the positivity check no longer depends on that mapping at all.
    assert check_solution_positivity(EULER_SOLUTION, {}, DOMAIN, exclude={"vel1"}) is True


def test_declared_constants_are_substituted_before_sampling():
    """A solution written in terms of a declared symbol must still be sampleable."""
    solution = {"rho": "2.0 + 0.5*sin(x)*cos(w*t)"}
    domain = {"x": [1.0, 3.0], "t": [0.0, 1.0]}
    assert check_solution_positivity(solution, {"w": 1.0}, domain) is True


def test_scalar_solution_still_works():
    assert check_solution_positivity("2.0 + 0.5*sin(x)", {}, {"x": [1.0, 3.0]}) is True
    assert check_solution_positivity("sin(x)", {}, {"x": [-1.0, 1.0]}) is False


def test_config_field_defaults_to_empty():
    from vvkit.config import MMSConfig

    cfg = MMSConfig(operator="0", solution="x")
    assert cfg.positivity_exclude == []
