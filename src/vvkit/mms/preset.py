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

"""MMS preset solution families and scaling diagnostics."""

import numpy as np
import sympy as sp


def preset_trigonometric_1d(
    x_sym: sp.Symbol,
    t_sym: sp.Symbol | None = None,
    freq: float = 2.0,
) -> sp.Expr:
    """Trigonometric manufactured solution preset: sin(freq * pi * x) * exp(-t)."""
    if t_sym is not None:
        return sp.sin(freq * sp.pi * x_sym) * sp.exp(-t_sym)
    return sp.sin(freq * sp.pi * x_sym)


def preset_exponential_1d(
    x_sym: sp.Symbol,
    t_sym: sp.Symbol | None = None,
    alpha: float = 1.0,
) -> sp.Expr:
    """Exponential manufactured solution preset: exp(alpha * x) * exp(-t)."""
    if t_sym is not None:
        return sp.exp(alpha * x_sym) * sp.exp(-t_sym)
    return sp.exp(alpha * x_sym)


def preset_polynomial_1d(
    x_sym: sp.Symbol,
    t_sym: sp.Symbol | None = None,
    degree: int = 3,
) -> sp.Expr:
    """Polynomial manufactured solution preset: x^degree * (1 + t)."""
    if t_sym is not None:
        return (x_sym**degree) * (1 + t_sym)
    return x_sym**degree


def preset_boundary_layer_1d(
    x_sym: sp.Symbol,
    L: float = 1.0,
    thickness: float = 0.05,
) -> sp.Expr:
    """Boundary-layer manufactured solution preset: 1 - exp(-x / thickness)."""
    return 1 - sp.exp(-x_sym / thickness)


def check_domain_positivity(
    expr: sp.Expr,
    symbols: list[sp.Symbol],
    domain: dict[str, tuple[float, float]],
    num_samples: int = 20,
) -> bool:
    """Sample solution over the domain and return True if all values are strictly positive (> 0).

    Cites: PROJECT_SPEC.md Section 3.1.
    """
    if not symbols:
        return True
    
    # We only sample symbols that have domain bounds
    valid_syms = [s for s in symbols if str(s) in domain]
    if not valid_syms:
        return True
        
    # scipy first, so a manufactured solution built on a special function can be
    # sampled here instead of raising NameError.
    func = sp.lambdify(valid_syms, expr, modules=["scipy", "numpy"])
    
    grids_1d = []
    for s in valid_syms:
        bounds = domain[str(s)]
        grids_1d.append(np.linspace(bounds[0], bounds[1], num_samples))
        
    mesh = np.meshgrid(*grids_1d, indexing="ij")
    vals = func(*mesh)
    
    return bool(np.all(vals > 0))


def check_solution_positivity(
    solution: str | dict[str, str],
    symbols_dict: dict[str, float] | None = None,
    domain_dict: dict[str, list[float]] | None = None,
    exclude: set[str] | None = None,
    num_samples: int = 20,
) -> bool:
    """Positivity of the fields written in ``mms.solution``, checked by their own names.

    A system of equations names its parts twice: once for the operator, as the conserved
    quantities it is written in (dens, mom1, mom2, etot), and once for the solution, as
    the primitives the author actually manufactured (rho, press, vel1, vel2). The two
    name sets do not have to agree, and on every Athena++ study here they do not.

    ``parse_mms_problem`` keys the problems it returns by the OPERATOR's names and
    attaches ``manufactured_sol=u_m.get(operator_key, 0)`` to each -- a lookup into a
    dict keyed by the SOLUTION's names. When the two name sets are disjoint that lookup
    misses every time and silently yields the constant 0, which is never strictly
    positive. So the positivity check reported failure on every run of every system
    study, for a reason with nothing to do with positivity: it was sampling zero.

    This reads the solution directly, which is the only place those fields have names at
    all, so ``exclude`` can be written in the same names the config uses.
    """
    solutions = {"u": solution} if isinstance(solution, str) else solution
    symbols_dict = symbols_dict or {}
    domain_dict = domain_dict or {}
    exclude = exclude or set()

    sym_objs: dict[str, sp.Symbol] = {name: sp.Symbol(name) for name in symbols_dict}
    for name in domain_dict:
        sym_objs.setdefault(name, sp.Symbol(name))
    for var in ("x", "y", "z", "t"):
        sym_objs.setdefault(var, sp.Symbol(var))

    domain_syms = [sym_objs[v] for v in domain_dict]
    domain_bounds = {v: tuple(domain_dict[v]) for v in domain_dict}

    # Constants have to be substituted before sampling. A solution may legitimately be
    # written in terms of a declared symbol -- an angular frequency, an adiabatic index --
    # and lambdify over the domain variables alone would raise on the free symbol rather
    # than evaluate it.
    const_sub = {sym_objs[name]: value for name, value in symbols_dict.items()}

    for name, sol_str in solutions.items():
        if name in exclude:
            continue
        expr = sp.sympify(sol_str, locals=sym_objs)
        if const_sub:
            expr = expr.subs(const_sub)
        if not check_domain_positivity(
            expr, symbols=domain_syms, domain=domain_bounds, num_samples=num_samples
        ):
            return False
    return True
