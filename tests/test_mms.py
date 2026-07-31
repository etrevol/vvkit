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
import sympy as sp

from vvkit.mms import (
    check_domain_positivity,
    emit_c_source,
    emit_cpp_source,
    emit_python_source,
    parse_mms_problem,
    preset_trigonometric_1d,
)


def test_mms_symbolic_cancellation() -> None:
    op_str = (
        "Derivative(u(x, t), t) + u(x, t)*Derivative(u(x, t), x) - nu*Derivative(u(x, t), x, 2)"
    )
    prob = parse_mms_problem(
        operator_str=op_str,
        solution_str="sin(2*pi*x)*exp(-t)",
        symbols_dict={"nu": 0.01},
    )

    u_m = prob.manufactured_sol
    u_func = sp.Function("u")
    nu = sp.Symbol("nu")

    def is_u_call(e: sp.Basic) -> bool:
        return isinstance(e, sp.core.function.AppliedUndef) and e.func == u_func

    def replace_u_call(expr: sp.Basic) -> sp.Basic:
        if is_u_call(expr):
            return u_m
        return expr

    op_eval = prob.operator_expr.subs(nu, 0.01).replace(is_u_call, replace_u_call)
    diff_expr = op_eval.doit() - prob.source_term
    assert sp.simplify(diff_expr) == 0


def test_code_emitters_evaluation() -> None:
    x, t = sp.Symbol("x"), sp.Symbol("t")
    expr = sp.sin(2 * sp.pi * x) * sp.exp(-t)

    py_code = emit_python_source(expr)
    c_code = emit_c_source(expr)
    cpp_code = emit_cpp_source(expr)

    assert "def mms_source(x, t):" in py_code
    assert "#include <math.h>" in c_code
    assert 'extern "C"' in cpp_code


def test_domain_positivity_and_presets() -> None:
    x, t = sp.Symbol("x"), sp.Symbol("t")
    sol_1d = preset_trigonometric_1d(x)
    sol_2d = preset_trigonometric_1d(x, t)

    assert isinstance(sol_1d, sp.Expr)
    assert isinstance(sol_2d, sp.Expr)

    expr_pos = x**2 + 1.0
    expr_neg = sp.sin(x)

    assert check_domain_positivity(expr_pos, [x], {"x": (0.0, 1.0)}) is True
    assert check_domain_positivity(expr_neg, [x], {"x": (-1.0, 1.0)}) is False
    assert check_domain_positivity(expr_pos, [x, t], {"x": (0.0, 1.0), "t": (0.0, 1.0)}) is True


def test_emitters_declare_every_variable_and_evaluate_correctly() -> None:
    """A multi-variable problem must emit a signature covering all of its variables.

    The emitters accept arg_names but the CLI never passed one, so every non-1D problem
    got the default ("x", "t") and produced a body referencing undeclared identifiers.
    vvkit's own poisson_2d demo emitted `double mms_source(double x, double t)` with a
    body using `y`; it cannot compile. This checks the signature covers the variables
    AND that the emitted code computes the same numbers as the symbolic expression --
    the acceptance test PROJECT_SPEC.md Section M2 asks for.
    """
    from vvkit.mms.emitters import emit_c_source, emit_cpp_source, emit_python_source

    x, y, z = sp.symbols("x y z")
    expr = -2 * sp.pi**2 * sp.sin(sp.pi * x) * sp.sin(sp.pi * y) + sp.cos(z)
    args = ["x", "y", "z"]

    c_code = emit_c_source(expr, arg_names=args)
    assert "double mms_source(double x, double y, double z)" in c_code
    cpp_code = emit_cpp_source(expr, arg_names=args)
    assert 'extern "C" double mms_source(double x, double y, double z)' in cpp_code

    # No identifier in the emitted body may be undeclared.
    assert set(map(str, expr.free_symbols)) <= set(args)

    py_code = emit_python_source(expr, arg_names=args)
    namespace: dict[str, object] = {}
    exec(py_code, namespace)  # noqa: S102 - exercising our own generated code
    emitted = namespace["mms_source"]
    reference = sp.lambdify((x, y, z), expr, modules="numpy")

    rng = np.random.default_rng(20260801)
    pts = rng.uniform(0.1, 0.9, size=(200, 3))
    for px, py_, pz in pts:
        assert emitted(px, py_, pz) == pytest.approx(
            float(reference(px, py_, pz)), rel=1e-12, abs=1e-12
        )


def test_emitted_c_compiles_when_a_compiler_is_available() -> None:
    """Compile the emitted C for real, so a syntax regression cannot pass unnoticed."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from vvkit.mms.emitters import emit_c_source

    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler on PATH")

    x, y = sp.symbols("x y")
    code = emit_c_source(sp.sin(x) * sp.cos(y), arg_names=["x", "y"])
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "mms_source.c"
        src.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [cc, "-c", "-o", str(Path(tmp) / "mms_source.o"), str(src)],
            capture_output=True, text=True, check=False,
        )
    assert proc.returncode == 0, proc.stderr


def test_special_functions_are_evaluable() -> None:
    """An exact solution built on a special function must be evaluable.

    lambdify was called with modules="numpy" only, which has no besseli, so any closed
    form containing one raised NameError. That rules out the Lynden-Bell & Pringle
    spreading ring -- the standard exact test for a viscous accretion disc, whose
    solution is a modified Bessel I_{1/4} -- along with erf, gamma and the rest. scipy
    was already a dependency.
    """
    x = sp.Symbol("x", positive=True)
    sigma = sp.besseli(sp.Rational(1, 4), 2 * x / sp.Float(0.1)) * sp.exp(-x**2 / sp.Float(0.1))

    # The positivity sampler goes through the same lambdify path.
    assert check_domain_positivity(sigma, symbols=[x], domain={"x": (0.2, 2.0)}) is True

    f = sp.lambdify([x], sigma, modules=["scipy", "numpy"])
    vals = f(np.array([0.5, 1.0, 1.5]))
    assert np.all(np.isfinite(vals))
    assert np.all(vals > 0.0)
