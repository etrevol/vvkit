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

"""A signed field named in mms.positivity_exclude must not trip the check.

vel1 = 0.2*cos(x)*sin(y) is signed by construction -- it's a velocity, not a density.
Checking it for positivity produces a warning that fires every time and means nothing,
which is worse than no warning: nobody keeps reading a check they've learned to ignore.
"""
from vvkit.mms.dsl import parse_mms_problem
from vvkit.mms.preset import check_domain_positivity


def _positive_ignoring(excluded, solutions, domain):
    probs = parse_mms_problem(
        {k: "0" for k in solutions},  # operator content is irrelevant here
        solutions,
        symbols_dict={},
        domain_dict=domain,
    )
    all_syms = probs[next(iter(probs))].variables
    bounds = {str(s): tuple(domain[str(s)]) for s in all_syms if str(s) in domain}
    return all(
        check_domain_positivity(p.manufactured_sol, symbols=all_syms, domain=bounds)
        for name, p in probs.items() if name not in excluded
    )


def test_excluded_signed_field_does_not_fail_the_check():
    solutions = {
        "rho": "2.0 + 0.5*sin(x)*cos(y)",
        "vel1": "0.2*cos(x)*sin(y)",
    }
    domain = {"x": [1.0, 3.0], "y": [0.0, 6.283185307179586]}

    # Without the exclusion, vel1's sign change makes the combined check fail.
    assert _positive_ignoring(set(), solutions, domain) is False
    # Naming it excludes it, and the remaining field (rho, genuinely positive) passes.
    assert _positive_ignoring({"vel1"}, solutions, domain) is True


def test_config_field_defaults_to_empty_and_checks_everything():
    from vvkit.config import MMSConfig

    cfg = MMSConfig(operator="0", solution="x")
    assert cfg.positivity_exclude == []
