"""Pint-backed unit definitions, dimension analysis, Pi groups, and unit conversion."""

from functools import lru_cache

import pint
import sympy as sp
from sympy.core.relational import Relational

DIMENSIONLESS_FUNCS = {
    sp.sin,
    sp.cos,
    sp.tan,
    sp.cot,
    sp.sec,
    sp.csc,
    sp.asin,
    sp.acos,
    sp.atan,
    sp.sinh,
    sp.cosh,
    sp.tanh,
    sp.coth,
    sp.asinh,
    sp.acosh,
    sp.atanh,
    sp.exp,
    sp.log,
    sp.erf,
    sp.erfc,
    sp.gamma,
    sp.factorial,
    sp.Heaviside,
    sp.sign,
}

PRESERVE_DIM_FUNCS = {sp.Abs, sp.re, sp.im, sp.conjugate}


@lru_cache(maxsize=1)
def registry():
    return pint.UnitRegistry()


def unit_dimensions(unit):
    if not unit:
        return None
    dimensions = registry().get_dimensionality(unit)
    return {str(name): sp.Rational(str(power)) for name, power in dimensions.items() if power}


def add_dimensions(left, right, multiplier=1):
    result = dict(left)
    for name, value in right.items():
        result[name] = result.get(name, 0) + multiplier * value
        if result[name] == 0:
            result.pop(name)
    return result


def _format_dim(value):
    if value is None:
        return None
    if isinstance(value, list):
        return [_format_dim(item) for item in value]
    return {key: str(exponent) for key, exponent in value.items()}


def check_dimensions(expr, symbols):
    unknown, issues = set(), []

    def dim(value):
        if isinstance(value, sp.MatrixBase):
            rows = []
            for r in range(value.rows):
                rows.append([dim(value[r, c]) for c in range(value.cols)])
            return rows
        if isinstance(value, (sp.Equality, Relational)):
            if isinstance(value.lhs, sp.MatrixBase) and isinstance(value.rhs, sp.MatrixBase):
                if value.lhs.shape != value.rhs.shape:
                    issues.append("Matrix equation sides have different shapes")
                    return None
                rows = []
                for r in range(value.lhs.rows):
                    row = []
                    for c in range(value.lhs.cols):
                        row.append(dim(sp.Eq(value.lhs[r, c], value.rhs[r, c], evaluate=False)))
                    rows.append(row)
                return rows
            left, right = dim(value.lhs), dim(value.rhs)
            if value.lhs == 0:
                return right
            if value.rhs == 0:
                return left
            if left is not None and right is not None and left != right:
                issues.append("Relational sides have different dimensions")
            return left if left == right else None
        if isinstance(value, (sp.And, sp.Or, sp.Not)):
            for arg in value.args:
                dim(arg)
            return {}
        if isinstance(value, sp.Derivative):
            result = dim(value.expr)
            for variable, order in value.variable_count:
                divisor = dim(variable)
                if result is None or divisor is None or isinstance(result, list):
                    return None
                result = add_dimensions(result, divisor, -order)
            return result
        if isinstance(value, sp.Integral):
            result = dim(value.function)
            for limits in value.limits:
                variable_dim = dim(limits[0])
                if len(limits) == 3:
                    for bound in limits[1:]:
                        if bound not in (sp.oo, -sp.oo, sp.Integer(0)):
                            bound_dim = dim(bound)
                            if (
                                bound_dim is not None
                                and variable_dim is not None
                                and bound_dim != variable_dim
                            ):
                                issues.append("Integration bound dimension differs from variable dimension")
                if result is None or variable_dim is None or isinstance(result, list):
                    return None
                result = add_dimensions(result, variable_dim)
            return result
        if isinstance(value, sp.Sum):
            result = dim(value.function)
            for limits in value.limits:
                if len(limits) == 3:
                    for bound in limits[1:]:
                        if bound not in (sp.oo, -sp.oo):
                            bdim = dim(bound)
                            if bdim:
                                issues.append("Summation index bounds must be dimensionless")
            return result
        if isinstance(value, sp.Piecewise):
            branch_dims = []
            for expr_i, cond_i in value.args:
                if cond_i is not sp.true and cond_i is not sp.false:
                    dim(cond_i)
                branch_dims.append(dim(expr_i))
            known = [item for item in branch_dims if item is not None]
            if known and any(item != known[0] for item in known):
                issues.append("Piecewise branches have incompatible dimensions")
            return known[0] if known and len(known) == len(branch_dims) else None
        if isinstance(value, sp.Symbol) or (value.is_Function and value.func.__name__ in symbols):
            name = str(value) if isinstance(value, sp.Symbol) else value.func.__name__
            result = unit_dimensions(symbols.get(name, {}).get("unit"))
            if result is None:
                unknown.add(name)
            return result
        if value.is_number:
            return {}
        if isinstance(value, sp.Add):
            terms = [dim(item) for item in value.args if item != 0]
            known = [item for item in terms if item is not None]
            if known and any(item != known[0] for item in known):
                issues.append("Addition contains incompatible dimensions")
            return known[0] if known and len(known) == len(terms) else None
        if isinstance(value, sp.Mul):
            result = {}
            for item in value.args:
                part = dim(item)
                if part is None or isinstance(part, list):
                    return None
                result = add_dimensions(result, part)
            return result
        if isinstance(value, sp.Pow):
            base, power = dim(value.base), dim(value.exp)
            if power:
                issues.append("Exponent must be dimensionless")
            if base is None or power is None or isinstance(base, list):
                return None
            if value.exp.is_number:
                return {key: exponent * value.exp for key, exponent in base.items()}
            if base:
                issues.append("Dimensional base with variable exponent")
            return {} if not base else None
        if value.func in PRESERVE_DIM_FUNCS:
            return dim(value.args[0])
        if value.func in {sp.Min, sp.Max}:
            args = [dim(item) for item in value.args]
            known = [item for item in args if item is not None]
            if known and any(item != known[0] for item in known):
                issues.append(f"{value.func.__name__} arguments have incompatible dimensions")
            return known[0] if known and len(known) == len(args) else None
        if value.func == sp.atan2:
            y_dim, x_dim = dim(value.args[0]), dim(value.args[1])
            if y_dim is not None and x_dim is not None and y_dim != x_dim:
                issues.append("atan2 arguments must have the same dimensions")
            return {} if (y_dim is not None and x_dim is not None) else None
        if value.func in DIMENSIONLESS_FUNCS:
            argument = dim(value.args[0])
            if argument:
                issues.append(f"{value.func.__name__} argument must be dimensionless")
            return {} if argument is not None else None
        unknown.add(str(value.func))
        return None

    dimension = dim(expr)
    has_missing = dimension is None or (
        isinstance(dimension, list) and any(item is None for row in dimension for item in row)
    )
    return {
        "consistent": False if issues else None if unknown or has_missing else True,
        "dimensions": _format_dim(dimension),
        "issues": issues,
        "unknown": sorted(unknown),
    }


def pi_groups(names, symbols, parser):
    if not names or len(names) > 50:
        raise ValueError("pi_groups requires between 1 and 50 variable names")
    columns = [unit_dimensions(symbols.get(name, {}).get("unit")) for name in names]
    if any(column is None for column in columns):
        raise ValueError("Declare a unit for every variable before pi_groups")
    dimensions = sorted(set().union(*(set(column) for column in columns)))
    matrix = sp.Matrix([[column.get(name, 0) for column in columns] for name in dimensions])
    if not dimensions:
        matrix = sp.zeros(0, len(names))
    basis = matrix.nullspace()
    return {
        "variables": names,
        "rank": matrix.rank(),
        "independent_groups": len(basis),
        "groups": [
            str(sp.prod(parser.symbol(name) ** power for name, power in zip(names, vector)))
            for vector in basis
        ],
        "note": "Groups are a nonunique basis. They do not determine the unknown physical function.",
    }


def convert_units(from_unit, to_unit, expr=None):
    ureg = registry()
    if expr is None:
        expr = sp.Integer(1)
    if expr.is_number and expr.is_real:
        numeric = float(expr.evalf())
        converted = ureg.Quantity(numeric, from_unit).to(to_unit)
        magnitude = converted.magnitude
        exact_or_float = sp.nsimplify(magnitude, rational=True, tolerance=1e-12)
        if abs(float(exact_or_float.evalf()) - magnitude) > 1e-11 * max(1.0, abs(magnitude)):
            exact_or_float = sp.Float(magnitude, 15)
        return {
            "from_unit": str(ureg.Unit(from_unit)),
            "to_unit": str(ureg.Unit(to_unit)),
            "value": str(exact_or_float),
            "numeric": magnitude,
            "expression": exact_or_float,
        }
    # Symbolic expression: requires multiplicative (non-offset) unit conversion.
    q_one = ureg.Quantity(1.0, from_unit).to(to_unit)
    factor_float = q_one.magnitude
    factor = sp.nsimplify(factor_float, rational=True, tolerance=1e-12)
    if abs(float(factor.evalf()) - factor_float) > 1e-11 * max(1.0, abs(factor_float)):
        factor = sp.Float(factor_float, 15)
    converted_expr = sp.simplify(expr * factor)
    return {
        "from_unit": str(ureg.Unit(from_unit)),
        "to_unit": str(ureg.Unit(to_unit)),
        "factor": str(factor),
        "numeric_factor": factor_float,
        "value": str(converted_expr),
        "expression": converted_expr,
    }
