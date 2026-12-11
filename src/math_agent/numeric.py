"""High-precision numerical root-finding and real/complex contour integration via mpmath."""

from __future__ import annotations

import mpmath
import sympy as sp

from math_agent.parsing import MathInputError


def _as_residual(expr: sp.Basic) -> sp.Basic:
    if isinstance(expr, sp.Equality):
        return expr.lhs - expr.rhs
    return expr


def _mp_to_sympy(val, precision: int) -> sp.Basic:
    tol = mpmath.mpf(10) ** (-(precision - 2))
    if isinstance(val, mpmath.mpc):
        re_v, im_v = val.real, val.imag
        if abs(im_v) < tol * max(mpmath.mpf(1), abs(re_v)):
            return sp.Float(mpmath.nstr(re_v, precision), precision)
        re_s = (
            sp.Integer(0)
            if abs(re_v) < tol * abs(im_v)
            else sp.Float(mpmath.nstr(re_v, precision), precision)
        )
        im_s = sp.Float(mpmath.nstr(im_v, precision), precision)
        return re_s + im_s * sp.I
    return sp.Float(mpmath.nstr(val, precision), precision)


def _eval_mp_constant(expr: sp.Basic, precision: int):
    if expr is sp.oo:
        return mpmath.inf
    if expr is -sp.oo:
        return -mpmath.inf
    if expr.free_symbols:
        raise MathInputError(
            f"Numeric parameter must be constant, got free symbols: {sorted(expr.free_symbols, key=str)}"
        )
    val = complex(expr.evalf(precision + 10))
    if abs(val.imag) == 0:
        return mpmath.mpf(str(sp.re(expr).evalf(precision + 10)))
    return mpmath.mpc(
        mpmath.mpf(str(sp.re(expr).evalf(precision + 10))),
        mpmath.mpf(str(sp.im(expr).evalf(precision + 10))),
    )


def compute_nsolve(expr, params: dict, parser) -> dict:
    """High-precision numerical root finding via mpmath / SymPy nsolve."""
    precision = params.get("precision", 20)
    if type(precision) is not int or not 5 <= precision <= 80:
        raise MathInputError("precision must be an integer between 5 and 80")

    all_poly = bool(params.get("all_poly_roots", False))
    real_only = bool(params.get("real_only", False))
    work_dps = precision + 15

    # Mode 1: All roots of a univariate polynomial via mpmath.polyroots
    if all_poly:
        if isinstance(expr, list):
            raise MathInputError(
                "all_poly_roots requires a single univariate polynomial equation or expression"
            )
        var_name = params.get("variable")
        if not var_name:
            vars_param = params.get("variables")
            if isinstance(vars_param, list) and len(vars_param) == 1:
                var_name = vars_param[0]
            else:
                raise MathInputError("all_poly_roots requires variable")
        var = parser.symbol(var_name)
        res_expr = _as_residual(expr)
        extra_syms = res_expr.free_symbols - {var}
        if extra_syms:
            raise MathInputError(
                f"nsolve requires a numeric equation; free parameters remain: {sorted(extra_syms, key=str)}"
            )
        try:
            poly = sp.Poly(sp.together(res_expr).as_numer_denom()[0], var)
        except Exception as exc:
            raise MathInputError(f"Expression is not a polynomial in {var}: {exc}") from exc
        if poly.degree() < 1 or poly.degree() > 100:
            raise MathInputError("Polynomial degree must be between 1 and 100")

        with mpmath.workdps(work_dps):
            coeffs = [_eval_mp_constant(c, work_dps) for c in poly.all_coeffs()]
            roots = mpmath.polyroots(coeffs, maxsteps=200, extraprec=precision)
            f_num = sp.lambdify(var, res_expr, modules=["mpmath"])
            tol_imag = mpmath.mpf(10) ** (-(precision - 3))
            solutions = []
            expressions = []
            residuals = []
            for rt in roots:
                if (
                    real_only
                    and isinstance(rt, mpmath.mpc)
                    and abs(rt.imag) > tol_imag * max(mpmath.mpf(1), abs(rt.real))
                ):
                    continue
                sym_rt = _mp_to_sympy(rt, precision)
                res_val = abs(f_num(rt))
                solutions.append({str(var): str(sym_rt)})
                expressions.append(sp.Eq(var, sym_rt, evaluate=False))
                residuals.append(mpmath.nstr(res_val, 6))

        return {
            "solutions": solutions,
            "expressions": expressions,
            "residuals": residuals,
            "precision": precision,
            "method": "mpmath.polyroots",
        }

    # Mode 2: Single equation or multivariate system with initial guess(es)
    equations = [_as_residual(item) for item in (expr if isinstance(expr, list) else [expr])]
    if "variables" in params:
        var_names = params["variables"]
        if isinstance(var_names, str):
            var_names = [var_names]
        variables = [parser.symbol(name) for name in var_names]
    elif "variable" in params:
        variables = [parser.symbol(params["variable"])]
    else:
        raise MathInputError("nsolve requires variable or variables")

    if len(equations) != len(variables):
        raise MathInputError(
            f"nsolve requires equal number of equations ({len(equations)}) and variables ({len(variables)})"
        )
    all_syms = set().union(*(eq.free_symbols for eq in equations))
    extra = all_syms - set(variables)
    if extra:
        raise MathInputError(
            f"nsolve requires numeric equations; free parameters remain: {sorted(extra, key=str)}"
        )

    initial = params.get("initial")
    if initial is None:
        raise MathInputError("nsolve requires initial guess (or set all_poly_roots=true for polynomials)")

    with mpmath.workdps(work_dps):
        if len(variables) == 1:
            var = variables[0]
            f_num = sp.lambdify(var, equations[0], modules=["mpmath"])
            if isinstance(initial, list) and len(initial) == 2:
                x0 = tuple(_eval_mp_constant(parser.parse(str(item)), work_dps) for item in initial)
                root = mpmath.findroot(f_num, x0, tol=mpmath.mpf(10) ** (-precision))
            else:
                init_val = initial[0] if isinstance(initial, list) else initial
                x0 = _eval_mp_constant(parser.parse(str(init_val)), work_dps)
                root = mpmath.findroot(f_num, x0, tol=mpmath.mpf(10) ** (-precision))
            sym_rt = _mp_to_sympy(root, precision)
            res_val = abs(f_num(root))
            return {
                "solutions": [{str(var): str(sym_rt)}],
                "expressions": [sp.Eq(var, sym_rt, evaluate=False)],
                "residuals": [mpmath.nstr(res_val, 6)],
                "precision": precision,
                "method": "mpmath.findroot",
            }

        if not isinstance(initial, list) or len(initial) != len(variables):
            raise MathInputError("For multivariate nsolve, initial must be a list matching variables length")
        init_vals = [parser.parse(str(item)) for item in initial]
        sol_vec = sp.nsolve(equations, variables, init_vals, prec=precision)
        f_nums = [sp.lambdify(variables, eq, modules=["mpmath"]) for eq in equations]
        mp_args = [_eval_mp_constant(val, work_dps) for val in sol_vec]
        max_res = max(abs(fn(*mp_args)) for fn in f_nums)
        sol_dict = {str(v): str(val) for v, val in zip(variables, sol_vec)}
        exprs = [sp.Eq(v, val, evaluate=False) for v, val in zip(variables, sol_vec)]
        return {
            "solutions": [sol_dict],
            "expressions": exprs,
            "residuals": [mpmath.nstr(max_res, 6)],
            "precision": precision,
            "method": "sympy.nsolve",
        }


def verify_nsolve(source, output: dict, params: dict, parser) -> dict:
    """Independently re-evaluate equation residuals at all nsolve roots at elevated precision."""
    solutions = output.get("solutions", [])
    if not solutions:
        return {"status": "unresolved", "reason": "No numerical solutions to verify"}
    precision = int(params.get("precision", 20))
    work_dps = precision + 15
    tol = mpmath.mpf(10) ** (-max(6, precision - 5))
    equations = [_as_residual(item) for item in (source if isinstance(source, list) else [source])]

    checks = []
    all_ok = True
    any_bad = False
    with mpmath.workdps(work_dps):
        for sol in solutions:
            vars_list = [parser.symbol(name) for name in sol]
            vals = [_eval_mp_constant(parser.parse(val), work_dps) for val in sol.values()]
            max_res = mpmath.mpf(0)
            for eq in equations:
                fn = sp.lambdify(vars_list, eq, modules=["mpmath"])
                max_res = max(max_res, abs(fn(*vals)))
            ok = bool(max_res < tol)
            if not ok:
                all_ok = False
                if max_res > mpmath.mpf("1e-3"):
                    any_bad = True
            checks.append({"solution": sol, "max_residual": mpmath.nstr(max_res, 6), "passed": ok})

    if all_ok:
        return {
            "status": "numerically_checked",
            "method": f"mpmath residual verification at {work_dps} digits (tol={mpmath.nstr(tol, 3)})",
            "checks": checks,
            "scope": "Checks residual magnitude at returned roots only; does not certify root completeness.",
        }
    return {
        "status": "counterexample" if any_bad else "unresolved",
        "method": "mpmath residual verification",
        "checks": checks,
    }


def compute_nintegrate(expr: sp.Basic, params: dict, parser) -> dict:
    """High-precision numerical integration on real intervals or complex paths/contours via mpmath.quad."""
    precision = params.get("precision", 15)
    if type(precision) is not int or not 5 <= precision <= 50:
        raise MathInputError("precision must be an integer between 5 and 50")
    var = parser.symbol(params.get("variable", "x"))
    extra = expr.free_symbols - {var}
    if extra:
        raise MathInputError(
            f"nintegrate requires a numeric integrand; free parameters remain: {sorted(extra, key=str)}"
        )

    work_dps = precision + 12
    contour = params.get("contour")
    path = params.get("path")

    with mpmath.workdps(work_dps):
        f_num = sp.lambdify(var, expr, modules=["mpmath"])

        if contour == "circle":
            center = _eval_mp_constant(parser.parse(str(params.get("center", "0"))), work_dps)
            radius = _eval_mp_constant(parser.parse(str(params.get("radius", "1"))), work_dps)
            start_angle = _eval_mp_constant(parser.parse(str(params.get("start_angle", "0"))), work_dps)
            end_angle = _eval_mp_constant(parser.parse(str(params.get("end_angle", "2*pi"))), work_dps)
            orient = params.get("orientation", "ccw")
            if orient not in {"ccw", "cw"}:
                raise MathInputError("orientation must be 'ccw' or 'cw'")
            sign = 1 if orient == "ccw" else -1

            def arc_integrand(t):
                z_t = center + radius * mpmath.exp(mpmath.j * t)
                dz_dt = mpmath.j * radius * mpmath.exp(mpmath.j * t)
                return sign * f_num(z_t) * dz_dt

            val, err = mpmath.quad(arc_integrand, [start_angle, end_angle], error=True)
            mode = "complex_circle_contour"
        elif path is not None:
            if not isinstance(path, list) or len(path) < 2 or len(path) > 32:
                raise MathInputError("path must be a list of 2 to 32 complex/real vertices")
            verts = [_eval_mp_constant(parser.parse(str(pt)), work_dps) for pt in path]
            val, err = mpmath.quad(f_num, verts, error=True)
            mode = "complex_polygonal_path"
        else:
            if "lower" not in params or "upper" not in params:
                raise MathInputError("nintegrate requires lower/upper bounds, path, or contour='circle'")
            lo = _eval_mp_constant(parser.parse(str(params["lower"])), work_dps)
            hi = _eval_mp_constant(parser.parse(str(params["upper"])), work_dps)
            pts = [_eval_mp_constant(parser.parse(str(p)), work_dps) for p in params.get("points", [])]
            val, err = mpmath.quad(f_num, [lo, *pts, hi], error=True)
            mode = "real_interval"

        sym_val = _mp_to_sympy(val, precision)
        return {
            "result": sym_val,
            "error_estimate": mpmath.nstr(err, 6),
            "precision": precision,
            "mode": mode,
        }
