"""Symbolic operations and explicit, operation-specific checks."""

import itertools

import sympy as sp
from sympy.tensor.array import ImmutableDenseNDimArray

from math_agent.complex_analysis import (
    compute_contour_integral,
    compute_residue,
    find_interval_singularities,
    find_singularities,
    verify_contour_integral,
    verify_residue_laurent,
)
from math_agent.mechanics import (
    compute_hamilton_equations,
    compute_lagrange_equations,
    compute_tensor_contract,
)
from math_agent.numeric import compute_nintegrate, compute_nsolve, verify_nsolve
from math_agent.parsing import MathInputError, Parser
from math_agent.smt import smt_check as run_smt_check
from math_agent.smt import z3_decide_predicate
from math_agent.units import check_dimensions, convert_units, pi_groups, unit_dimensions

PARAMETERS = {
    # Algebraic simplification and transformation
    "simplify": set(),
    "expand": {"hints"},
    "factor": set(),
    "trigsimp": set(),
    "powsimp": set(),
    "radsimp": set(),
    "cancel": set(),
    "together": set(),
    "apart": {"variable"},
    "collect": {"variable", "variables"},
    "nsimplify": {"rational"},
    "refine": {"assumptions"},
    "substitute": {"substitutions"},
    "evalf": {"precision", "substitutions"},
    # Calculus and transforms
    "diff": {"variable", "variables", "order"},
    "integrate": {"variable", "variables", "lower", "upper"},
    "series": {"variable", "point", "order", "remove_order"},
    "limit": {"variable", "point", "direction"},
    "summation": {"variable", "lower", "upper"},
    "laplace_transform": {"variable", "transform_variable", "noconds"},
    "inverse_laplace_transform": {"variable", "transform_variable"},
    "fourier_transform": {"variable", "transform_variable"},
    "inverse_fourier_transform": {"variable", "transform_variable"},
    # Complex analysis
    "singularities": {"variable", "region", "center", "radius"},
    "residue": {"variable", "point"},
    "contour_integral": {"variable", "contour", "center", "radius", "orientation", "poles"},
    # Equations, inequalities, numerical solvers, ODEs, PDEs
    "solve": {"variable", "variables"},
    "solveset": {"variable", "domain"},
    "linsolve": {"variable", "variables"},
    "nonlinsolve": {"variable", "variables"},
    "nsolve": {"variable", "variables", "initial", "precision", "all_poly_roots", "real_only"},
    "nintegrate": {
        "variable",
        "lower",
        "upper",
        "points",
        "path",
        "contour",
        "center",
        "radius",
        "start_angle",
        "end_angle",
        "orientation",
        "precision",
    },
    "reduce_inequalities": {"variable", "variables"},
    "dsolve": {"ics", "hint", "functions"},
    "pdsolve": {"function", "hint"},
    # Linear algebra, matrix calculus, vector calculus, tensors
    "determinant": set(),
    "inverse": set(),
    "rank": set(),
    "nullspace": set(),
    "rref": set(),
    "charpoly": {"variable"},
    "eigenvalues": set(),
    "eigenvects": set(),
    "matrix_exp": set(),
    "jacobian": {"variables"},
    "hessian": {"variables"},
    "matrix_diff": {"variables"},
    "gradient": {"variables", "coordinate_system"},
    "divergence": {"variables", "coordinate_system"},
    "curl": {"variables", "coordinate_system"},
    "laplacian": {"variables", "coordinate_system"},
    "tensor_contract": {"einsum", "axes", "permutation", "outer"},
    # Discretization, variational & analytical mechanics, units, logic/SMT
    "finite_diff_weights": {"order", "points", "point"},
    "euler_equations": {"functions", "variables"},
    "lagrange_equations": {"coordinates", "forces", "variable"},
    "hamilton_equations": {"coordinates", "momenta", "variable", "observable"},
    "dimensions": set(),
    "pi_groups": {"variables"},
    "convert_units": {"from_unit", "to_unit", "value"},
    "ask": {"predicate", "assumptions"},
    "smt_check": {"mode", "assumptions", "timeout_ms"},
}

EQUIVALENCE_OPS = {
    "simplify",
    "expand",
    "factor",
    "trigsimp",
    "powsimp",
    "radsimp",
    "cancel",
    "together",
    "apart",
    "collect",
    "refine",
}

Q_PREDICATES = {
    "real": sp.Q.real,
    "complex": sp.Q.complex,
    "positive": sp.Q.positive,
    "negative": sp.Q.negative,
    "nonnegative": sp.Q.nonnegative,
    "nonpositive": sp.Q.nonpositive,
    "nonzero": sp.Q.nonzero,
    "zero": sp.Q.zero,
    "integer": sp.Q.integer,
    "even": sp.Q.even,
    "odd": sp.Q.odd,
    "rational": sp.Q.rational,
    "irrational": sp.Q.irrational,
    "finite": sp.Q.finite,
    "infinite": sp.Q.infinite,
    "hermitian": sp.Q.hermitian,
    "symmetric": sp.Q.symmetric,
    "invertible": sp.Q.invertible,
    "positive_definite": sp.Q.positive_definite,
}

SOLVESET_DOMAINS = {
    "complex": sp.S.Complexes,
    "real": sp.S.Reals,
    "integers": sp.S.Integers,
    "naturals": sp.S.Naturals,
    "positive": sp.Interval.open(0, sp.oo),
    "nonnegative": sp.Interval(0, sp.oo),
}

NO_EXPRESSION_OPS = {"pi_groups", "finite_diff_weights", "convert_units"}

WITNESS_POOL = [
    sp.Integer(2),
    sp.Integer(3),
    sp.Integer(5),
    sp.Integer(7),
    sp.Rational(1, 2),
    sp.Rational(3, 2),
    sp.Integer(-2),
    sp.Integer(-3),
    sp.Rational(-1, 2),
    sp.Integer(1),
    sp.Integer(0),
    sp.Integer(-1),
    sp.Rational(1, 3),
    sp.Integer(-5),
]


def output_domains(expressions, parser):
    for expr in expressions:
        if isinstance(expr, (sp.Basic, sp.MatrixBase)):
            for power in expr.atoms(sp.Pow):
                if power.exp.is_negative and power.base.free_symbols:
                    parser.requirements.add(f"Ne({power.base}, 0)")
    return sorted(parser.requirements)


def validate_context(context):
    if len(context["symbols"]) > 500:
        raise MathInputError("At most 500 symbols may be declared")
    parser = Parser(context["symbols"])
    for spec in context["symbols"].values():
        if spec.get("unit"):
            unit_dimensions(spec["unit"])
    for constraint in context.get("constraints", []):
        parsed = parser.parse(constraint)
        if not isinstance(parsed, (sp.Basic, bool)) or isinstance(parsed, sp.MatrixBase):
            raise MathInputError(f"Invalid constraint expression: {constraint}")
    text_total = sum(map(len, context.get("assumptions", []) + context.get("boundary_conditions", [])))
    if text_total > 64000:
        raise MathInputError("Context text budget exceeded")


def variable_list(parameters, parser, key="variables", max_count=30):
    names = parameters.get(key)
    if names is None and key == "variables" and "variable" in parameters:
        names = parameters["variable"]
    if names is None:
        names = []
    if isinstance(names, str):
        names = [names]
    if not isinstance(names, list) or not names or len(names) > max_count:
        raise MathInputError(f"Supply {key} as a list of 1 to {max_count} names")
    return [parser.symbol(name) for name in names]


def bounded_order(parameters, default=1):
    value = parameters.get("order", default)
    if type(value) is not int or not 0 <= value <= 30:
        raise MathInputError("order must be an integer between 0 and 30")
    return value


def json_math(value):
    if isinstance(value, dict):
        return {str(key): json_math(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_math(item) for item in value]
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    return str(value)


def _normalize_for_latex(expr):
    """Flatten nested unevaluated Mul/Add trees so SymPy's LaTeX printer renders
    signs and products cleanly without simplifying algebraic identities."""
    if isinstance(expr, sp.MatrixBase):
        return expr.applyfunc(_normalize_for_latex)
    if not isinstance(expr, sp.Basic) or not expr.args:
        return expr
    if isinstance(expr, sp.Mul):
        sign = 1
        num_factors = []
        den_factors = []

        def _collect(node):
            nonlocal sign
            if isinstance(node, sp.Mul):
                for arg in node.args:
                    _collect(arg)
                return
            cleaned = _normalize_for_latex(node)
            if cleaned is sp.S.One:
                return
            if cleaned is sp.S.NegativeOne:
                sign = -sign
                return
            if isinstance(cleaned, sp.Number) and cleaned.is_negative:
                sign = -sign
                cleaned = -cleaned
                if cleaned is sp.S.One:
                    return
            if isinstance(cleaned, sp.Pow) and cleaned.exp.is_Number and cleaned.exp.is_negative:
                den_factors.append(cleaned)
            else:
                num_factors.append(cleaned)

        _collect(expr)
        coeff = sp.Integer(sign)
        others = []
        for factor in num_factors:
            if isinstance(factor, sp.Number) and factor.is_rational:
                coeff = coeff * factor
            else:
                others.append(factor)
        ordered = []
        if coeff == 0:
            return sp.Integer(0)
        if coeff != 1 or (not others and not den_factors):
            ordered.append(coeff)
        ordered.extend(others)
        ordered.extend(den_factors)
        if len(ordered) == 1:
            return ordered[0]
        return sp.Mul(*ordered, evaluate=False)
    if isinstance(expr, sp.Add):
        terms = []
        for arg in expr.args:
            if isinstance(arg, sp.Add):
                terms.extend(_normalize_for_latex(sub) for sub in arg.args)
            else:
                terms.append(_normalize_for_latex(arg))
        return sp.Add(*terms, evaluate=False)
    new_args = tuple(_normalize_for_latex(arg) for arg in expr.args)
    if new_args == expr.args:
        return expr
    try:
        return expr.func(*new_args, evaluate=False)
    except TypeError:
        return expr.func(*new_args)


def _expr_latex(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return r",\; ".join(sp.latex(_normalize_for_latex(item)) for item in value)
    if isinstance(value, (sp.Basic, sp.MatrixBase)):
        return sp.latex(_normalize_for_latex(value))
    return None


def build_assumptions(parser, context, extra=None, target=None):
    parsed_constraints = [
        parser.parse(text).doit() for text in list(context.get("constraints", [])) + list(extra or [])
    ]
    relevant = None
    if target is not None:
        if isinstance(target, (list, tuple)):
            relevant = set().union(*(getattr(item, "free_symbols", set()) for item in target))
        else:
            relevant = set(getattr(target, "free_symbols", set()))
        # Expand to the connected component of symbols linked by constraints.
        changed = True
        while changed:
            changed = False
            for constraint in parsed_constraints:
                c_syms = getattr(constraint, "free_symbols", set())
                if c_syms & relevant and not c_syms <= relevant:
                    relevant |= c_syms
                    changed = True
        parsed_constraints = [c for c in parsed_constraints if getattr(c, "free_symbols", set()) & relevant]

    clauses = []
    for name, spec in context.get("symbols", {}).items():
        if spec.get("kind") == "function":
            continue
        sym = parser.symbols.get(name)
        if sym is None or (relevant is not None and sym not in relevant):
            continue
        for prop, truth in spec.get("properties", {}).items():
            pred = Q_PREDICATES.get(prop)
            if pred is not None:
                clauses.append(pred(sym) if truth else ~pred(sym))
    clauses.extend(parsed_constraints)
    if not clauses:
        return True
    return sp.And(*clauses)


def _vector_gradient(expr, variables, system):
    if system == "cartesian":
        return sp.Matrix([sp.diff(expr, var) for var in variables])
    if len(variables) != 3:
        raise MathInputError(f"{system} coordinates require exactly 3 variables")
    if system == "cylindrical":
        r, theta, z = variables
        return sp.Matrix([sp.diff(expr, r), sp.diff(expr, theta) / r, sp.diff(expr, z)])
    if system == "spherical":
        r, theta, phi = variables
        return sp.Matrix(
            [
                sp.diff(expr, r),
                sp.diff(expr, theta) / r,
                sp.diff(expr, phi) / (r * sp.sin(theta)),
            ]
        )
    raise MathInputError("coordinate_system must be cartesian, cylindrical, or spherical")


def _vector_divergence(vector, variables, system):
    if len(vector) != len(variables):
        raise MathInputError("Vector and coordinate counts must match")
    if system == "cartesian":
        return sum(sp.diff(item, var) for item, var in zip(vector, variables))
    if len(variables) != 3:
        raise MathInputError(f"{system} coordinates require exactly 3 variables")
    if system == "cylindrical":
        r, theta, z = variables
        vr, vt, vz = vector
        return sp.diff(r * vr, r) / r + sp.diff(vt, theta) / r + sp.diff(vz, z)
    if system == "spherical":
        r, theta, phi = variables
        vr, vt, vp = vector
        return (
            sp.diff(r**2 * vr, r) / r**2
            + sp.diff(sp.sin(theta) * vt, theta) / (r * sp.sin(theta))
            + sp.diff(vp, phi) / (r * sp.sin(theta))
        )
    raise MathInputError("coordinate_system must be cartesian, cylindrical, or spherical")


def _vector_curl(vector, variables, system):
    if len(variables) != 3 or len(vector) != 3:
        raise MathInputError("curl requires 3D vector and 3 coordinates")
    if system == "cartesian":
        a, b, c = variables
        u, v, w = vector
        return sp.Matrix(
            [
                sp.diff(w, b) - sp.diff(v, c),
                sp.diff(u, c) - sp.diff(w, a),
                sp.diff(v, a) - sp.diff(u, b),
            ]
        )
    if system == "cylindrical":
        r, theta, z = variables
        vr, vt, vz = vector
        return sp.Matrix(
            [
                sp.diff(vz, theta) / r - sp.diff(vt, z),
                sp.diff(vr, z) - sp.diff(vz, r),
                (sp.diff(r * vt, r) - sp.diff(vr, theta)) / r,
            ]
        )
    if system == "spherical":
        r, theta, phi = variables
        vr, vt, vp = vector
        st = sp.sin(theta)
        return sp.Matrix(
            [
                (sp.diff(st * vp, theta) - sp.diff(vt, phi)) / (r * st),
                (sp.diff(vr, phi) / st - sp.diff(r * vp, r)) / r,
                (sp.diff(r * vt, r) - sp.diff(vr, theta)) / r,
            ]
        )
    raise MathInputError("coordinate_system must be cartesian, cylindrical, or spherical")


def _laplacian(expr, variables, system):
    if isinstance(expr, (list, tuple, sp.MatrixBase)):
        vec = list(expr)
        if system == "cartesian":
            return sp.Matrix([sum(sp.diff(comp, var, 2) for var in variables) for comp in vec])
        # Exact identity in orthogonal curvilinear coordinates: grad(div v) - curl(curl v)
        grad_div = _vector_gradient(_vector_divergence(vec, variables, system), variables, system)
        curl_curl = _vector_curl(_vector_curl(vec, variables, system), variables, system)
        return sp.simplify(grad_div - curl_curl)
    if system == "cartesian":
        return sum(sp.diff(expr, var, 2) for var in variables)
    if len(variables) != 3:
        raise MathInputError(f"{system} coordinates require exactly 3 variables")
    if system == "cylindrical":
        r, theta, z = variables
        return sp.diff(r * sp.diff(expr, r), r) / r + sp.diff(expr, theta, 2) / r**2 + sp.diff(expr, z, 2)
    if system == "spherical":
        r, theta, phi = variables
        st = sp.sin(theta)
        return (
            sp.diff(r**2 * sp.diff(expr, r), r) / r**2
            + sp.diff(st * sp.diff(expr, theta), theta) / (r**2 * st)
            + sp.diff(expr, phi, 2) / (r**2 * st**2)
        )
    raise MathInputError("coordinate_system must be cartesian, cylindrical, or spherical")


def _map_expr(expr, fn):
    if isinstance(expr, list):
        return [fn(item) for item in expr]
    if isinstance(expr, tuple):
        return tuple(fn(item) for item in expr)
    return fn(expr)


def _substitute_requirements(requirements, pairs, context_symbols):
    updated = set()
    for req_text in requirements:
        req_parser = Parser(context_symbols)
        try:
            req_expr = req_parser.parse(req_text)
            subbed = req_expr.subs(pairs, simultaneous=True).replace(
                lambda node: isinstance(node, sp.Subs), lambda node: node.doit()
            )
            simplified = sp.simplify(subbed)
        except Exception:  # noqa: BLE001
            updated.add(req_text)
            continue
        if simplified is sp.true:
            continue
        if simplified is sp.false:
            updated.add("False")
            continue
        updated.add(str(simplified))
    return updated


def calculate(request, context):
    operation = request["operation"]
    params = request.get("parameters", {})
    if set(params) - PARAMETERS[operation]:
        allowed = sorted(PARAMETERS[operation])
        raise MathInputError(
            f"Unexpected parameters for {operation}: {sorted(set(params) - PARAMETERS[operation])}. "
            f"Allowed parameters for {operation}: {allowed}"
        )
    parser = Parser(context["symbols"])
    parser.requirements.update(request.get("inherited_domains", []))
    text = request.get("expression")
    expr = parser.parse(text) if text else None
    part = request.get("expression_part", "whole")
    if part != "whole":
        if not isinstance(expr, sp.Equality):
            raise MathInputError("lhs/rhs projection requires an equation")
        expr = getattr(expr, part)
    if expr is None and operation not in NO_EXPRESSION_OPS:
        raise MathInputError("This operation requires an expression or expression_id")

    # Unit and logic operations with custom payloads
    if operation == "pi_groups":
        data = pi_groups(params.get("variables", []), context["symbols"], parser)
        return {
            "value": data,
            "expressions": data["groups"],
            "latex": [sp.latex(parser.parse(group)) for group in data["groups"]],
            "domain_requirements": output_domains([parser.parse(group) for group in data["groups"]], parser),
        }
    if operation == "dimensions":
        return {
            "value": check_dimensions(expr, context["symbols"]),
            "expressions": [],
            "latex": [],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "domain_requirements": sorted(parser.requirements),
        }
    if operation == "convert_units":
        from_unit = params.get("from_unit")
        to_unit = params.get("to_unit")
        if not from_unit or not to_unit:
            raise MathInputError("convert_units requires from_unit and to_unit")
        val_expr = (
            expr
            if expr is not None
            else (parser.parse(str(params["value"])) if "value" in params else sp.Integer(1))
        )
        converted = convert_units(from_unit, to_unit, val_expr)
        sym_expr = converted.pop("expression")
        return {
            "value": converted,
            "expressions": [str(sym_expr)],
            "latex": [sp.latex(sym_expr)],
            "domain_requirements": output_domains([sym_expr], parser),
        }
    if operation == "ask":
        pred_name = params.get("predicate", "")
        pred = Q_PREDICATES.get(pred_name)
        if pred is None:
            raise MathInputError(f"Unsupported predicate; choose from {sorted(Q_PREDICATES)}")
        assumptions = build_assumptions(parser, context, params.get("assumptions"), target=expr)
        eval_expr = sp.together(expr) if isinstance(expr, sp.Basic) else expr
        answer = sp.ask(pred(eval_expr), assumptions)
        engine_used = "sympy"
        smt_details = None
        if answer is None and isinstance(eval_expr, sp.Basic):
            z3_ans, z3_info = z3_decide_predicate(
                pred_name, eval_expr, parser, context, extra_assumptions=params.get("assumptions")
            )
            if z3_ans is not None:
                answer = z3_ans
                engine_used = "z3"
                smt_details = z3_info
            elif z3_info is not None:
                smt_details = z3_info
        out = {
            "value": answer,
            "engine": engine_used,
            "expressions": [str(expr)],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(_normalize_for_latex(expr))],
            "domain_requirements": sorted(parser.requirements),
            "note": f"Tri-state logical query (true/false/null) via {engine_used} under declared properties and constraints.",
        }
        if smt_details is not None:
            out["smt_details"] = smt_details
        return out
    if operation == "smt_check":
        mode = params.get("mode", "prove")
        timeout_ms = params.get("timeout_ms", 5000)
        report = run_smt_check(
            expr,
            parser,
            context,
            mode=mode,
            extra_assumptions=params.get("assumptions"),
            timeout_ms=timeout_ms,
        )
        return {
            "value": report,
            "expressions": [str(expr)],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(_normalize_for_latex(expr))],
            "domain_requirements": sorted(parser.requirements),
            "note": "Checked with Z3 SMT solver (nonlinear real/integer arithmetic).",
        }

    # Simplification and algebraic transformations
    if operation == "simplify":
        result = _map_expr(expr, sp.simplify)
    elif operation == "expand":
        hints = params.get("hints") or []
        valid_hints = {"trig", "complex", "log", "power_exp", "power_base", "mul", "multinomial", "func"}
        if not isinstance(hints, list) or not set(hints) <= valid_hints:
            raise MathInputError(f"hints must be a subset of {sorted(valid_hints)}")
        kwargs = {hint: True for hint in hints}
        result = _map_expr(expr, lambda e: sp.expand(e, **kwargs))
    elif operation == "factor":
        result = _map_expr(expr, sp.factor)
    elif operation == "trigsimp":
        result = _map_expr(expr, sp.trigsimp)
    elif operation == "powsimp":
        result = _map_expr(expr, sp.powsimp)
    elif operation == "radsimp":
        result = _map_expr(expr, sp.radsimp)
    elif operation == "cancel":
        result = _map_expr(expr, sp.cancel)
    elif operation == "together":
        result = _map_expr(expr, sp.together)
    elif operation == "apart":
        var = parser.symbol(params["variable"]) if "variable" in params else None
        result = _map_expr(expr, lambda e: sp.apart(e, var) if var is not None else sp.apart(e))
    elif operation == "collect":
        if "variables" in params:
            syms = variable_list(params, parser)
        elif "variable" in params:
            syms = parser.symbol(params["variable"])
        else:
            raise MathInputError("collect requires variable or variables")
        result = _map_expr(expr, lambda e: sp.collect(e, syms))
    elif operation == "nsimplify":
        rat = bool(params.get("rational", False))
        result = _map_expr(expr, lambda e: sp.nsimplify(e, rational=rat))
    elif operation == "refine":
        assumptions = build_assumptions(parser, context, params.get("assumptions"), target=expr)
        result = _map_expr(expr, lambda e: sp.refine(e, assumptions))
    elif operation == "substitute":
        replacements = params.get("substitutions", {})
        if not isinstance(replacements, dict) or len(replacements) > 100:
            raise MathInputError("substitutions must be a mapping with at most 100 entries")
        pre_reqs = set(parser.requirements)
        pair_parser = Parser(context["symbols"])
        pairs = [(pair_parser.parse(key), pair_parser.parse(value)) for key, value in replacements.items()]
        result = _map_expr(
            expr,
            lambda e: e.subs(pairs, simultaneous=True).replace(
                lambda node: isinstance(node, sp.Subs), lambda node: node.doit()
            ),
        )
        parser.requirements = _substitute_requirements(pre_reqs, pairs, context["symbols"]) | set(
            pair_parser.requirements
        )
    elif operation == "evalf":
        precision = params.get("precision", 15)
        if type(precision) is not int or not 1 <= precision <= 100:
            raise MathInputError("precision must be an integer between 1 and 100")
        raw_subs = params.get("substitutions", {})
        pre_reqs = set(parser.requirements)
        pair_parser = Parser(context["symbols"])
        pairs = [(pair_parser.parse(key), pair_parser.parse(value)) for key, value in raw_subs.items()]
        subs_map = dict(pairs)
        result = _map_expr(expr, lambda e: e.evalf(precision, subs=subs_map or None))
        if pairs:
            parser.requirements = _substitute_requirements(pre_reqs, pairs, context["symbols"]) | set(
                pair_parser.requirements
            )

    # Calculus and integral transforms
    elif operation == "diff":
        if "variables" in params:
            specs = params["variables"]
            if not isinstance(specs, list) or not specs or len(specs) > 30:
                raise MathInputError("variables must be a non-empty list")
            args = []
            for item in specs:
                if isinstance(item, list) and len(item) == 2:
                    if type(item[1]) is not int or not 0 <= item[1] <= 30:
                        raise MathInputError("derivative order must be an integer between 0 and 30")
                    args.extend([parser.symbol(item[0]), item[1]])
                elif isinstance(item, str):
                    args.append(parser.symbol(item))
                else:
                    raise MathInputError("variables entries must be symbol names or [name, order]")
            result = sp.diff(expr, *args)
        else:
            variable = parser.symbol(params.get("variable", ""))
            result = sp.diff(expr, variable, bounded_order(params))
    elif operation == "integrate":
        if "variables" in params:
            specs = params["variables"]
            if not isinstance(specs, list) or not specs or len(specs) > 6:
                raise MathInputError("variables must be a list of 1 to 6 integration specs")
            limits = []
            for item in specs:
                if isinstance(item, str):
                    limits.append(parser.symbol(item))
                elif isinstance(item, dict) and "variable" in item:
                    var = parser.symbol(item["variable"])
                    lo, hi = item.get("lower"), item.get("upper")
                    if (lo is None) != (hi is None):
                        raise MathInputError("Supply both integration bounds or neither")
                    limits.append(var if lo is None else (var, parser.parse(lo), parser.parse(hi)))
                else:
                    raise MathInputError(
                        "Each integration spec must be a variable name or {variable, lower, upper}"
                    )
            result = sp.integrate(expr, *limits)
        else:
            variable = parser.symbol(params.get("variable", ""))
            lower, upper = params.get("lower"), params.get("upper")
            if (lower is None) != (upper is None):
                raise MathInputError("Supply both integration bounds or neither")
            result = sp.integrate(
                expr, variable if lower is None else (variable, parser.parse(lower), parser.parse(upper))
            )
    elif operation == "series":
        variable = parser.symbol(params.get("variable", ""))
        result = sp.series(expr, variable, parser.parse(params.get("point", "0")), bounded_order(params, 6))
        if params.get("remove_order"):
            result = result.removeO()
    elif operation == "limit":
        variable = parser.symbol(params.get("variable", ""))
        direction = params.get("direction", "+-")
        if direction not in {"+", "-", "+-"}:
            raise MathInputError("direction must be +, -, or +-")
        result = sp.limit(expr, variable, parser.parse(params.get("point", "0")), dir=direction)
    elif operation == "summation":
        variable = parser.symbol(params.get("variable", ""))
        lower = parser.parse(params.get("lower", ""))
        upper = parser.parse(params.get("upper", ""))
        result = sp.summation(expr, (variable, lower, upper))
    elif operation == "laplace_transform":
        t = parser.symbol(params.get("variable", "t"))
        s = parser.symbol(params.get("transform_variable", "s"))
        noconds = bool(params.get("noconds", False))
        transformed = sp.laplace_transform(expr, t, s, noconds=noconds)
        if noconds:
            result = transformed
        else:
            fn, conv_plane, cond = transformed
            return {
                "value": {
                    "transform": str(fn),
                    "convergence_plane": str(conv_plane),
                    "condition": str(cond),
                },
                "expressions": [str(fn)],
                "input_expression": str(expr),
                "input_latex": _expr_latex(expr),
                "latex": [sp.latex(fn)],
                "domain_requirements": output_domains([fn], parser),
                "note": "Laplace transform includes region of convergence and conditions.",
            }
    elif operation == "inverse_laplace_transform":
        s = parser.symbol(params.get("variable", "s"))
        t = parser.symbol(params.get("transform_variable", "t"))
        result = sp.inverse_laplace_transform(expr, s, t)
    elif operation == "fourier_transform":
        x = parser.symbol(params.get("variable", "x"))
        k = parser.symbol(params.get("transform_variable", "k"))
        result = sp.fourier_transform(expr, x, k)
    elif operation == "inverse_fourier_transform":
        k = parser.symbol(params.get("variable", "k"))
        x = parser.symbol(params.get("transform_variable", "x"))
        result = sp.inverse_fourier_transform(expr, k, x)

    # Complex analysis
    elif operation == "singularities":
        var = parser.symbol(params.get("variable", "z"))
        region = params.get("region", "complex")
        valid_regions = {"complex", "real", "upper_half_plane", "lower_half_plane", "unit_circle", "disk"}
        if region not in valid_regions:
            raise MathInputError(f"region must be one of {sorted(valid_regions)}")
        center = parser.parse(str(params.get("center", "0")))
        radius = parser.parse(str(params["radius"])) if "radius" in params else None
        if region == "disk" and radius is None:
            raise MathInputError("disk region requires radius")
        assumptions = build_assumptions(parser, context, target=expr)
        report = find_singularities(expr, var, region, center, radius, assumptions, parser, context)
        pts = report.pop("points")
        return {
            "value": report,
            "expressions": [str(pt) for pt in pts],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(pt) for pt in pts],
            "domain_requirements": sorted(parser.requirements),
            "note": "Finite singularities classified via local leading-term/Laurent analysis.",
        }
    elif operation == "residue":
        var = parser.symbol(params.get("variable", "z"))
        if "point" not in params:
            raise MathInputError("residue requires point")
        point = parser.parse(str(params["point"]))
        info = compute_residue(expr, var, point)
        res_val = info["residue"]
        return {
            "value": {"residue": str(res_val), "singularity": info["singularity"]},
            "expressions": [str(res_val)],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(res_val)],
            "domain_requirements": output_domains([res_val], parser),
            "note": "Computed with SymPy residue; call verify_step for Laurent coefficient cross-check.",
        }
    elif operation == "contour_integral":
        var = parser.symbol(params.get("variable", "z"))
        contour = params.get("contour", "upper_half_plane")
        center = parser.parse(str(params.get("center", "0")))
        radius = parser.parse(str(params["radius"])) if "radius" in params else None
        orientation = params.get("orientation")
        explicit_poles = (
            [parser.parse(str(p)) for p in params["poles"]]
            if "poles" in params and params["poles"] is not None
            else None
        )
        assumptions = build_assumptions(parser, context, target=expr)
        report = compute_contour_integral(
            expr, var, contour, center, radius, orientation, explicit_poles, assumptions, parser, context
        )
        total = report.pop("integral")
        return {
            "value": report,
            "expressions": [str(total)],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(total)],
            "domain_requirements": output_domains([total], parser),
            "note": "Evaluated via Cauchy residue theorem; call verify_step for Laurent + mpmath cross-check.",
        }

    # Numerical root finding and numerical/contour integration (mpmath)
    elif operation == "nsolve":
        report = compute_nsolve(expr, params, parser)
        exprs = report["expressions"]
        return {
            "value": {
                "solutions": report["solutions"],
                "residuals": report["residuals"],
                "precision": report["precision"],
                "method": report["method"],
            },
            "solutions": report["solutions"],
            "expressions": [str(item) for item in exprs],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(item) for item in exprs],
            "domain_requirements": sorted(parser.requirements),
            "note": f"High-precision numerical roots via {report['method']}; call verify_step to check residuals.",
        }
    elif operation == "nintegrate":
        report = compute_nintegrate(expr, params, parser)
        val = report["result"]
        return {
            "value": {
                "result": str(val),
                "error_estimate": report["error_estimate"],
                "precision": report["precision"],
                "mode": report["mode"],
            },
            "expressions": [str(val)],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(val)],
            "domain_requirements": sorted(parser.requirements),
            "note": f"High-precision numerical integration via mpmath.quad ({report['mode']}).",
        }

    # Equations, inequalities, ODEs, PDEs
    elif operation == "solve":
        variables = variable_list(params, parser)
        solutions = sp.solve(expr, variables, dict=True)
        expressions = [
            sp.Eq(key, value, evaluate=False) for solution in solutions for key, value in solution.items()
        ]
        return {
            "value": json_math(solutions),
            "solutions": json_math(solutions),
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "expressions": [str(item) for item in expressions],
            "latex": [sp.latex(item) for item in expressions],
            "domain_requirements": output_domains(expressions, parser),
            "note": "All returned branches are preserved; this does not certify completeness of the solution set.",
        }
    elif operation == "solveset":
        variable = parser.symbol(params.get("variable", ""))
        domain_name = params.get("domain", "real" if variable.is_real else "complex")
        domain = SOLVESET_DOMAINS.get(domain_name)
        if domain is None:
            raise MathInputError(f"domain must be one of {sorted(SOLVESET_DOMAINS)}")
        result = sp.solveset(expr, variable, domain=domain)
    elif operation in {"linsolve", "nonlinsolve"}:
        variables = variable_list(params, parser)
        equations = expr if isinstance(expr, list) else [expr]
        solver = sp.linsolve if operation == "linsolve" else sp.nonlinsolve
        solved = solver(equations, variables)
        solutions = [{str(var): str(val) for var, val in zip(variables, tup)} for tup in solved]
        expressions = [sp.Eq(var, val, evaluate=False) for tup in solved for var, val in zip(variables, tup)]
        return {
            "value": json_math(solutions),
            "solutions": json_math(solutions),
            "set_representation": str(solved),
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "expressions": [str(item) for item in expressions],
            "latex": [sp.latex(item) for item in expressions],
            "domain_requirements": output_domains(expressions, parser),
            "note": f"Solved via {operation}; verify_step checks all returned branches.",
        }
    elif operation == "reduce_inequalities":
        result = sp.reduce_inequalities(expr, variable_list(params, parser))
    elif operation == "dsolve":
        ics = {parser.parse(key): parser.parse(value) for key, value in params.get("ics", {}).items()}
        kwargs = {"ics": ics or None}
        if "hint" in params:
            kwargs["hint"] = params["hint"]
        if "functions" in params:
            kwargs["func"] = [parser.parse(item) for item in params["functions"]]
        result = sp.dsolve(expr, **kwargs)
    elif operation == "pdsolve":
        kwargs = {}
        if "function" in params:
            kwargs["func"] = parser.parse(params["function"])
        if "hint" in params:
            kwargs["hint"] = params["hint"]
        result = sp.pdsolve(expr, **kwargs)
        generated = sorted(
            {
                fn.func.__name__
                for fn in result.atoms(sp.Function)
                if fn.func.__name__ not in parser.specs and fn.func.__name__ not in parser.symbols
            }
        )
        return {
            "value": json_math(result),
            "expressions": [str(result)],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(result)],
            "generated_functions": generated,
            "domain_requirements": output_domains([result], parser),
            "note": "Computed with SymPy pdsolve; arbitrary functions are listed in generated_functions.",
        }

    # Linear algebra, matrix calculus, vector calculus
    elif operation == "determinant":
        result = sp.Matrix(expr).det()
    elif operation == "inverse":
        result = sp.Matrix(expr).inv()
    elif operation == "rank":
        result = sp.Integer(sp.Matrix(expr).rank())
    elif operation == "nullspace":
        result = sp.Matrix(expr).nullspace()
    elif operation == "rref":
        reduced, pivots = sp.Matrix(expr).rref()
        return {
            "value": {"matrix": str(reduced), "pivots": list(pivots)},
            "expressions": [str(reduced)],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(reduced)],
            "domain_requirements": output_domains([reduced], parser),
        }
    elif operation == "charpoly":
        variable = parser.symbol(params.get("variable", "lam"))
        result = sp.Matrix(expr).charpoly(variable).as_expr()
    elif operation == "eigenvalues":
        eigenvalues = sp.Matrix(expr).eigenvals()
        return {
            "value": json_math(eigenvalues),
            "expressions": [str(key) for key in eigenvalues],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(key) for key in eigenvalues],
            "domain_requirements": output_domains(eigenvalues, parser),
        }
    elif operation == "eigenvects":
        eigs = sp.Matrix(expr).eigenvects()
        structured = [
            {
                "eigenvalue": str(val),
                "multiplicity": int(mult),
                "eigenvectors": [str(vec) for vec in vecs],
            }
            for val, mult, vecs in eigs
        ]
        flat_exprs = [str(val) for val, _, _ in eigs] + [str(vec) for _, _, vecs in eigs for vec in vecs]
        return {
            "value": structured,
            "eigensystem": structured,
            "expressions": flat_exprs,
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(val) for val, _, _ in eigs],
            "domain_requirements": output_domains(
                [val for val, _, _ in eigs] + [vec for _, _, vecs in eigs for vec in vecs], parser
            ),
        }
    elif operation == "matrix_exp":
        result = sp.Matrix(expr).exp()
    elif operation == "jacobian":
        result = sp.Matrix(expr).jacobian(variable_list(params, parser))
    elif operation == "hessian":
        result = sp.hessian(expr, variable_list(params, parser))
    elif operation == "matrix_diff":
        var_spec = params.get("variables")
        if isinstance(var_spec, str):
            var_matrix = sp.Matrix(parser.parse(var_spec))
        elif isinstance(var_spec, list):
            var_matrix = sp.Matrix([[parser.symbol(name) for name in row] for row in var_spec])
        else:
            raise MathInputError("matrix_diff requires variables as a matrix string or 2D symbol list")
        result = sp.Matrix(
            var_matrix.rows,
            var_matrix.cols,
            lambda i, j: sp.diff(expr, var_matrix[i, j]),
        )
    elif operation in {"gradient", "divergence", "curl", "laplacian"}:
        variables = variable_list(params, parser)
        system = params.get("coordinate_system", "cartesian")
        if operation == "gradient":
            result = _vector_gradient(expr, variables, system)
        elif operation == "divergence":
            result = _vector_divergence(list(expr), variables, system)
        elif operation == "curl":
            result = _vector_curl(list(expr), variables, system)
        else:
            result = _laplacian(expr, variables, system)

    # Discretization & variational calculus
    elif operation == "finite_diff_weights":
        points = [parser.parse(point) for point in params.get("points", [])]
        if not 1 <= len(points) <= 31:
            raise MathInputError("Supply 1 to 31 stencil points")
        result = sp.finite_diff_weights(
            bounded_order(params), points, parser.parse(params.get("point", "0"))
        )[-1][-1]
    elif operation == "euler_equations":
        functions = [parser.parse(item) for item in params.get("functions", [])]
        result = sp.euler_equations(expr, functions, variable_list(params, parser))
    elif operation == "tensor_contract":
        report = compute_tensor_contract(expr, params, parser)
        res = report["result"]
        expr_str = str(res.tolist()) if isinstance(res, ImmutableDenseNDimArray) else str(res)
        return {
            "value": {
                "result": expr_str,
                "shape": report["shape"],
                "rank": report["rank"],
            },
            "expressions": [expr_str],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(res)],
            "domain_requirements": sorted(parser.requirements),
            "note": "Computed with SymPy sympy.tensor.array.",
        }
    elif operation == "lagrange_equations":
        report = compute_lagrange_equations(expr, params, parser)
        eqs = report["equations"]
        return {
            "value": {
                "equations": [str(e) for e in eqs],
                "generalized_momenta": report["generalized_momenta"],
                "energy_function": report["energy_function"],
            },
            "expressions": [str(e) for e in eqs],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(e) for e in eqs],
            "domain_requirements": output_domains(eqs, parser),
            "note": "Euler-Lagrange equations d/dt(dL/dqdot) - dL/dq = Q with generalized momenta and energy.",
        }
    elif operation == "hamilton_equations":
        report = compute_hamilton_equations(expr, params, parser)
        eqs = report["equations"]
        return {
            "value": {
                "equations": [str(e) for e in eqs],
                "poisson_bracket": report["poisson_bracket"],
            },
            "expressions": [str(e) for e in eqs],
            "input_expression": str(expr),
            "input_latex": _expr_latex(expr),
            "latex": [sp.latex(e) for e in eqs],
            "domain_requirements": output_domains(eqs, parser),
            "note": "Canonical Hamilton equations qdot = dH/dp, pdot = -dH/dq.",
        }
    else:
        raise MathInputError(f"Unsupported operation: {operation}")

    expressions = list(result) if isinstance(result, (tuple, list)) else [result]
    if any(isinstance(item, sp.Basic) and item.has(sp.Integral) for item in expressions):
        note = "An unevaluated integral remains; computation is unresolved."
    else:
        note = "Computed with SymPy; request verify_step for an explicit check."
    return {
        "value": json_math(result),
        "expressions": [str(item) for item in expressions],
        "input_expression": None if expr is None else str(expr),
        "input_latex": _expr_latex(expr),
        "latex": [sp.latex(item) for item in expressions],
        "domain_requirements": output_domains(expressions, parser),
        "note": note,
    }


def _simplify_zero(diff, assumptions=True):
    residual = sp.simplify(diff)
    if _is_zero_obj(residual):
        return residual, True
    if assumptions is not True:
        refined = sp.simplify(sp.refine(residual, assumptions))
        if _is_zero_obj(refined):
            return refined, True
        residual = refined
    if not isinstance(residual, sp.MatrixBase):
        alt = sp.trigsimp(sp.expand(residual))
        if _is_zero_obj(alt):
            return alt, True
    return residual, False


def _is_zero_obj(value):
    if isinstance(value, sp.MatrixBase):
        return all(item == 0 for item in value)
    return value == 0


def _equation_sets_equal(left_eq, right_eq, assumptions=True):
    left_res = left_eq.lhs - left_eq.rhs
    right_res = right_eq.lhs - right_eq.rhs
    if right_res == 0:
        return left_res == 0
    ratio = sp.simplify(left_res / right_res)
    if ratio.is_number and ratio.is_nonzero:
        return True
    free = left_res.free_symbols | right_res.free_symbols
    if len(free) == 1:
        var = next(iter(free))
        domain = sp.S.Reals if var.is_real else sp.S.Complexes
        try:
            s_left = sp.solveset(left_eq, var, domain=domain)
            s_right = sp.solveset(right_eq, var, domain=domain)
            if not isinstance(s_left, sp.ConditionSet) and not isinstance(s_right, sp.ConditionSet):
                return s_left == s_right
        except Exception:  # noqa: BLE001
            return None
    return None


def residual_check(left, right, parser, requirements=(), constraints=(), check_solution_set=False):
    equations = isinstance(left, sp.Equality) and isinstance(right, sp.Equality)
    left_eq, right_eq = left, right
    if equations:
        left, right = left.lhs - left.rhs, right.lhs - right.rhs
    elif isinstance(left, sp.Equality) or isinstance(right, sp.Equality):
        return {
            "status": "unresolved",
            "reason": "Cannot compare an equation directly to a scalar expression",
        }
    context_assumptions = build_assumptions(
        parser, {"symbols": parser.specs, "constraints": constraints}, target=[left, right]
    )
    residual, zero = _simplify_zero(left - right, context_assumptions)
    domain = sorted(set(requirements) | parser.requirements)
    residual_tex = _expr_latex(residual)
    if zero:
        return {
            "status": "symbolically_checked",
            "method": "exact symbolic residual",
            "residual": str(residual),
            "residual_latex": residual_tex,
            "domain_requirements": domain,
            "scope": "Algebraic residual with declared symbol properties, constraints, and listed domain requirements.",
        }
    if equations:
        if check_solution_set:
            same = _equation_sets_equal(left_eq, right_eq, context_assumptions)
            if same is True:
                return {
                    "status": "symbolically_checked",
                    "method": "equation proportionality / solveset equivalence",
                    "residual": str(residual),
                    "residual_latex": residual_tex,
                    "domain_requirements": domain,
                }
            if same is False:
                return {
                    "status": "counterexample",
                    "method": "solveset mismatch",
                    "residual": str(residual),
                    "residual_latex": residual_tex,
                    "domain_requirements": domain,
                }
        return {
            "status": "unresolved",
            "reason": "Unequal equation residuals do not establish different solution sets (pass check_solution_set=true for solution-set check)",
            "residual": str(residual),
            "residual_latex": residual_tex,
            "domain_requirements": domain,
        }

    target_syms = left.free_symbols | right.free_symbols
    if not target_syms:
        values = [sp.simplify(left), sp.simplify(right)]
        if not any(value.has(sp.zoo, sp.nan, sp.oo, -sp.oo) for value in values):
            difference = sp.simplify(values[0] - values[1])
            nonzero = (
                any(item.is_zero is False for item in difference)
                if isinstance(difference, sp.MatrixBase)
                else difference.is_zero is False
            )
            if nonzero:
                return {
                    "status": "counterexample",
                    "method": "exact constant difference",
                    "witness": {},
                    "values": [str(value) for value in values],
                    "domain_requirements": domain,
                }

    all_conditions = [parser.parse(condition) for condition in list(domain) + list(constraints)]
    relevant = set(target_syms)
    changed = True
    while changed:
        changed = False
        for cond in all_conditions:
            c_syms = getattr(cond, "free_symbols", set())
            if c_syms & relevant and not c_syms <= relevant:
                relevant |= c_syms
                changed = True
    conditions = [cond for cond in all_conditions if getattr(cond, "free_symbols", set()) & relevant]
    symbols = sorted(relevant, key=str)
    strides = [1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
    for trial, stride in enumerate(strides):
        substitutions = {}
        for index, symbol in enumerate(symbols):
            facts = parser.specs.get(str(symbol), {}).get("properties", {})
            candidates = [
                val
                for val in WITNESS_POOL
                if all(getattr(val, f"is_{fact}", None) is truth for fact, truth in facts.items())
            ]
            if not candidates:
                return {
                    "status": "unresolved",
                    "residual": str(residual),
                    "residual_latex": residual_tex,
                    "domain_requirements": domain,
                }
            substitutions[symbol] = candidates[(index * stride + trial) % len(candidates)]
        valid = True
        for condition in conditions:
            tested = sp.simplify(condition.subs(substitutions).doit())
            if tested != sp.true:
                valid = False
                break
        if not valid:
            continue
        values = [sp.simplify(value.subs(substitutions)) for value in (left, right)]
        if any(value.has(sp.zoo, sp.nan, sp.oo, -sp.oo) for value in values):
            continue
        difference = sp.simplify(values[0] - values[1])
        nonzero = (
            any(item.is_zero is False for item in difference)
            if isinstance(difference, sp.MatrixBase)
            else difference.is_zero is False
        )
        if not difference.free_symbols and nonzero:
            return {
                "status": "counterexample",
                "method": "exact substitution witness",
                "witness": {str(key): str(value) for key, value in substitutions.items()},
                "values": [str(value) for value in values],
                "domain_requirements": domain,
            }
    return {
        "status": "unresolved",
        "residual": str(residual),
        "residual_latex": residual_tex,
        "domain_requirements": domain,
    }


def _evaluate_ode_ic(key_expr, solutions):
    """Evaluate a function-value or derivative initial/boundary condition against ODE solution(s)."""
    sol_list = solutions if isinstance(solutions, list) else [solutions]
    func_map = {sol.lhs.func: sol for sol in sol_list if isinstance(sol, sp.Equality)}

    # Derivative IC: Subs(Derivative(v(y), (y, k)), y, point)
    if isinstance(key_expr, sp.Subs) and isinstance(key_expr.expr, sp.Derivative):
        deriv = key_expr.expr
        target = deriv.expr
        sol = func_map.get(target.func)
        if sol is None or target.args != sol.lhs.args:
            return None
        diffed = sp.diff(sol.rhs, *deriv.variable_count)
        return diffed.subs(dict(zip(key_expr.variables, key_expr.point)))

    # Derivative IC at a symbolic point: Derivative(v(h), (h, k))
    if isinstance(key_expr, sp.Derivative):
        target = key_expr.expr
        sol = func_map.get(target.func)
        if sol is None or len(target.args) != len(sol.lhs.args):
            return None
        point_map = dict(zip(target.args, sol.lhs.args))
        var_counts = [(point_map.get(var, var), count) for var, count in key_expr.variable_count]
        diffed = sp.diff(sol.rhs, *var_counts)
        return diffed.subs(dict(zip(sol.lhs.args, target.args)))

    # Function-value IC: v(point)
    sol = func_map.get(key_expr.func)
    if sol is not None and len(key_expr.args) == len(sol.lhs.args):
        return sol.rhs.subs(dict(zip(sol.lhs.args, key_expr.args)))
    return None


def verify(step, reference=None):
    context = step["context"]
    constraints = context.get("constraints", [])
    output = step.get("output", {})
    symbols_with_generated = dict(context["symbols"])
    for fn_name in output.get("generated_functions", []):
        symbols_with_generated.setdefault(fn_name, {"kind": "function", "properties": {}, "unit": None})
    parser = Parser(symbols_with_generated)
    expressions = output.get("expressions", [])
    requirements = output.get("domain_requirements", [])
    if not expressions and step.get("expression"):
        expressions = [step["expression"]]
    if reference is not None:
        if len(expressions) != 1:
            raise MathInputError("Explicit reference checks require one scalar/matrix expression")
        ref_expr = parser.parse(reference)
        report = residual_check(parser.parse(expressions[0]), ref_expr, parser, requirements, constraints)
        return {**report, "reference_latex": _expr_latex(ref_expr)}

    operation = step.get("operation")
    request = step.get("request", {})
    params = request.get("parameters", {})
    source_text = output.get("input_expression") or request.get("expression")
    source = parser.parse(source_text) if source_text else None

    if operation == "dimensions":
        report = output["value"]
        return {
            "status": "dimensionally_consistent"
            if report["consistent"] is True
            else "dimensionally_inconsistent"
            if report["consistent"] is False
            else "unresolved",
            "method": "dimensional analysis only",
            "details": report,
        }

    if operation in {"solve", "linsolve", "nonlinsolve"}:
        checks = []
        equations = source if isinstance(source, list) else [source]
        for solution in output.get("solutions", []):
            replacements = {parser.symbol(name): parser.parse(value) for name, value in solution.items()}
            for equation in equations:
                residual = equation.lhs - equation.rhs if isinstance(equation, sp.Equality) else equation
                checks.append(
                    residual_check(
                        residual.subs(replacements), sp.Integer(0), parser, requirements, constraints
                    )
                )
        if not checks:
            return {"status": "unresolved", "reason": "No returned solution branch to check"}
        return {
            "status": "solution_residuals_checked"
            if all(c["status"] == "symbolically_checked" for c in checks)
            else "counterexample"
            if any(c["status"] == "counterexample" for c in checks)
            else "unresolved",
            "checks": checks,
            "scope": "Checks returned roots, not completeness or exclusion of singular branches.",
        }

    if operation == "solveset" and len(expressions) == 1:
        solved_set = parser.parse(expressions[0])
        if isinstance(solved_set, sp.FiniteSet) and len(solved_set) > 0:
            var = parser.symbol(params["variable"])
            residual_expr = source.lhs - source.rhs if isinstance(source, sp.Equality) else source
            checks = [
                residual_check(
                    residual_expr.subs(var, root), sp.Integer(0), parser, requirements, constraints
                )
                for root in solved_set
            ]
            return {
                "status": "solution_residuals_checked"
                if all(c["status"] == "symbolically_checked" for c in checks)
                else "counterexample"
                if any(c["status"] == "counterexample" for c in checks)
                else "unresolved",
                "checks": checks,
                "scope": "Checks all elements of returned FiniteSet.",
            }
        return {
            "status": "unresolved",
            "reason": "Automatic solveset verification supports non-empty FiniteSet",
        }

    if operation == "dsolve" and expressions:
        parsed_sols = [parser.parse(item) for item in expressions]
        sol_arg = parsed_sols[0] if len(parsed_sols) == 1 else parsed_sols
        ok, residual = sp.checkodesol(source, sol_arg)
        ok_all = all(ok) if isinstance(ok, list) else bool(ok)
        checks = []
        for key, value in params.get("ics", {}).items():
            actual = _evaluate_ode_ic(parser.parse(key), parsed_sols)
            if actual is None:
                return {
                    "status": "unresolved",
                    "reason": f"Could not evaluate boundary/initial condition {key}",
                }
            checks.append(residual_check(actual, parser.parse(value), parser, requirements, constraints))
        return {
            "status": "ode_residual_checked"
            if ok_all and all(c["status"] == "symbolically_checked" for c in checks)
            else "unresolved",
            "residual": str(residual),
            "initial_conditions": checks,
            "scope": "ODE and supplied function/derivative conditions checked; no uniqueness proof.",
        }

    if operation == "pdsolve" and len(expressions) == 1:
        solution = parser.parse(expressions[0])
        ok, residual = sp.checkpdesol(source, solution)
        return {
            "status": "pde_residual_checked" if ok else "unresolved",
            "residual": str(residual),
            "scope": "PDE residual back-substitution only; boundary conditions checked separately.",
        }

    if operation == "integrate" and len(expressions) == 1 and "variables" not in params:
        result = parser.parse(expressions[0])
        if result.has(sp.Integral):
            return {"status": "unresolved", "reason": "Integral was not evaluated"}
        var = parser.symbol(params["variable"])
        if "lower" not in params:
            return residual_check(sp.diff(result, var), source, parser, requirements, constraints)
        # Definite integral: check for interior real singularities before FTC antiderivative check
        lo, hi = parser.parse(params["lower"]), parser.parse(params["upper"])
        ctx_assumptions = build_assumptions(parser, context, target=[source, lo, hi])
        interior_sings, uncertain_sings = find_interval_singularities(
            source, var, lo, hi, ctx_assumptions, parser, context
        )
        if interior_sings or uncertain_sings:
            return {
                "status": "unresolved",
                "reason": (
                    "Interior singularity detected inside integration interval; naive FTC is invalid."
                    if interior_sings
                    else "Candidate singularity position relative to integration interval is undecided; add constraints to exclude interior poles before FTC verification."
                ),
                "interior_singularities": interior_sings,
                "uncertain_singularities": uncertain_sings,
            }
        antideriv = sp.integrate(source, var)
        if not antideriv.has(sp.Integral):
            ftc = antideriv.subs(var, hi) - antideriv.subs(var, lo)
            if not ftc.has(sp.zoo, sp.nan):
                check = residual_check(result, ftc, parser, requirements, constraints)
                if check["status"] == "symbolically_checked":
                    check["method"] = "antiderivative FTC check (interior singularity scan clean)"
                    return check
        return {"status": "unresolved", "reason": "Definite integral requires manual/reference verification"}

    if operation == "residue" and len(expressions) == 1:
        var = parser.symbol(params.get("variable", "z"))
        point = parser.parse(str(params["point"]))
        claimed = parser.parse(expressions[0])
        return verify_residue_laurent(
            source,
            var,
            point,
            claimed,
            lambda a, b: residual_check(a, b, parser, requirements, constraints),
        )

    if operation == "contour_integral" and len(expressions) == 1:
        var = parser.symbol(params.get("variable", "z"))
        claimed = parser.parse(expressions[0])
        return verify_contour_integral(
            source,
            var,
            params,
            output,
            claimed,
            parser,
            lambda a, b: residual_check(a, b, parser, requirements, constraints),
        )

    if operation == "nsolve":
        return verify_nsolve(source, output, params, parser)

    if operation == "smt_check":
        smt_val = output.get("value", {})
        smt_status = smt_val.get("status")
        if smt_status == "proved":
            return {
                "status": "smt_proved",
                "method": smt_val.get("method", "Z3 SMT proof"),
                "scope": smt_val.get("scope"),
            }
        if smt_status == "counterexample":
            return {
                "status": "counterexample",
                "method": smt_val.get("method", "Z3 SMT counterexample"),
                "witness": smt_val.get("witness"),
            }
        return {
            "status": "unresolved",
            "reason": smt_val.get("reason") or f"SMT check status: {smt_status}",
            "details": smt_val,
        }

    if operation in EQUIVALENCE_OPS and len(expressions) == 1:
        return residual_check(source, parser.parse(expressions[0]), parser, requirements, constraints)

    if operation == "inverse" and len(expressions) == 1:
        mat = sp.Matrix(source)
        inv_mat = sp.Matrix(parser.parse(expressions[0]))
        return residual_check(mat * inv_mat, sp.eye(mat.rows), parser, requirements, constraints)

    if operation == "eigenvalues" and expressions:
        mat = sp.Matrix(source)
        checks = [
            residual_check(
                (mat - parser.parse(val) * sp.eye(mat.rows)).det(),
                sp.Integer(0),
                parser,
                requirements,
                constraints,
            )
            for val in expressions
        ]
        return {
            "status": "symbolically_checked"
            if all(c["status"] == "symbolically_checked" for c in checks)
            else "unresolved",
            "method": "characteristic determinant det(A - lambda*I) = 0",
            "checks": checks,
        }

    if operation == "eigenvects" and output.get("eigensystem"):
        mat = sp.Matrix(source)
        checks = []
        for entry in output["eigensystem"]:
            lam = parser.parse(entry["eigenvalue"])
            for vec_text in entry["eigenvectors"]:
                vec = sp.Matrix(parser.parse(vec_text))
                checks.append(residual_check(mat * vec, lam * vec, parser, requirements, constraints))
        return {
            "status": "symbolically_checked"
            if checks and all(c["status"] == "symbolically_checked" for c in checks)
            else "unresolved",
            "method": "eigenpair check A*v = lambda*v",
            "checks": checks,
        }

    if operation == "nullspace":
        mat = sp.Matrix(source)
        if not expressions:
            return {
                "status": "symbolically_checked" if mat.rank() == mat.cols else "unresolved",
                "method": "full column rank check for empty nullspace",
            }
        checks = [
            residual_check(
                mat * sp.Matrix(parser.parse(vec)), sp.zeros(mat.rows, 1), parser, requirements, constraints
            )
            for vec in expressions
        ]
        return {
            "status": "symbolically_checked"
            if all(c["status"] == "symbolically_checked" for c in checks)
            else "unresolved",
            "method": "nullspace check A*v = 0",
            "checks": checks,
        }

    if operation == "finite_diff_weights" and expressions:
        weights = [parser.parse(w) for w in expressions]
        points = [parser.parse(p) for p in params.get("points", [])]
        x0 = parser.parse(params.get("point", "0"))
        order = bounded_order(params)
        checks = []
        for k in range(len(points)):
            moment = sum(w * (p - x0) ** k for w, p in zip(weights, points))
            expected = sp.factorial(order) if k == order else sp.Integer(0)
            checks.append(residual_check(moment, expected, parser, requirements, constraints))
        return {
            "status": "symbolically_checked"
            if all(c["status"] == "symbolically_checked" for c in checks)
            else "unresolved",
            "method": f"polynomial exactness up to degree {len(points) - 1}",
            "checks": checks,
        }

    return {
        "status": "unresolved",
        "reason": "This operation needs a supplied reference or a task-specific check",
    }


def compare(left, right, context, check_solution_set=False):
    parser = Parser(context["symbols"])
    constraints = context.get("constraints", [])
    left_values = left.get("output", {}).get("expressions", []) or (
        [left["expression"]] if left.get("expression") else []
    )
    right_values = right.get("output", {}).get("expressions", []) or (
        [right["expression"]] if right.get("expression") else []
    )
    if len(left_values) != 1 or len(right_values) != 1:
        return {
            "status": "unresolved",
            "reason": "compare requires one expression per branch; select scalar/matrix/equation results",
        }
    requirements = list(
        itertools.chain(
            left.get("output", {}).get("domain_requirements", []),
            right.get("output", {}).get("domain_requirements", []),
        )
    )
    return residual_check(
        parser.parse(left_values[0]),
        parser.parse(right_values[0]),
        parser,
        requirements,
        constraints,
        check_solution_set=check_solution_set,
    )
