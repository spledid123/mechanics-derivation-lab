"""Safe, bounded mathematical AST interpreter without eval/sympify."""

import ast
import re

import sympy as sp

MAX_EXPRESSION_LENGTH = 32768
MAX_AST_NODES = 4096
MAX_LIST_LENGTH = 1000
MAX_MATRIX_ENTRIES = 1000
MAX_EXPONENT_MAGNITUDE = 200
MAX_FUNCTION_ARGS = 32

ALLOWED_PROPERTIES = {
    "real",
    "complex",
    "positive",
    "negative",
    "nonnegative",
    "nonpositive",
    "nonzero",
    "zero",
    "integer",
    "even",
    "odd",
    "rational",
    "irrational",
    "finite",
    "infinite",
    "commutative",
}


class MathInputError(ValueError):
    pass


def _as_vector(value):
    matrix = sp.Matrix(value)
    if 1 not in matrix.shape:
        raise MathInputError("Expected a 1D vector or row/column matrix")
    return sp.Matrix(list(matrix))


def _dot(left, right):
    a, b = _as_vector(left), _as_vector(right)
    if len(a) != len(b):
        raise MathInputError("Vector lengths must match for dot product")
    return a.dot(b)


def _cross(left, right):
    a, b = _as_vector(left), _as_vector(right)
    if len(a) != 3 or len(b) != 3:
        raise MathInputError("cross product requires 3D vectors")
    return a.cross(b)


def _outer(left, right):
    a, b = _as_vector(left), _as_vector(right)
    return a * b.T


def _norm(value):
    matrix = sp.Matrix(value)
    return matrix.norm()


def _square_matrix(value, name):
    matrix = sp.Matrix(value)
    if matrix.rows != matrix.cols:
        raise MathInputError(f"{name} requires a square matrix")
    return matrix


def _sym_part(value):
    m = _square_matrix(value, "sym_part")
    return (m + m.T) / 2


def _skew_part(value):
    m = _square_matrix(value, "skew_part")
    return (m - m.T) / 2


def _dev_part(value):
    m = _square_matrix(value, "dev_part")
    return m - (sp.trace(m) / m.rows) * sp.eye(m.rows)


def _double_contraction(left, right):
    a, b = sp.Matrix(left), sp.Matrix(right)
    if a.shape != b.shape:
        raise MathInputError("double_contraction requires matrices of identical shape")
    return sp.trace(a.T * b)


def _invariants(value):
    m = _square_matrix(value, "invariants")
    i1 = sp.trace(m)
    if m.rows == 2:
        return [i1, m.det()]
    if m.rows == 3:
        i2 = sp.Rational(1, 2) * (i1**2 - sp.trace(m * m))
        i3 = m.det()
        return [i1, i2, i3]
    raise MathInputError("invariants supports 2x2 or 3x3 tensors")


def _subs(expr, *args):
    if len(args) == 2:
        return expr.subs(args[0], args[1])
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        return expr.subs(args[0], simultaneous=True)
    raise MathInputError("subs expects (expr, old, new) or (expr, [(old, new), ...])")


def _to_int(value, label):
    if isinstance(value, sp.Integer):
        return int(value)
    raise MathInputError(f"{label} must be an integer")


FUNCTIONS = {
    # Trigonometric and hyperbolic
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "sec": sp.sec,
    "csc": sp.csc,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "atan2": sp.atan2,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "coth": sp.coth,
    "asinh": sp.asinh,
    "acosh": sp.acosh,
    "atanh": sp.atanh,
    # Exponential, logarithmic, roots, complex, rounding
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "cbrt": sp.cbrt,
    "Abs": sp.Abs,
    "sign": sp.sign,
    "re": sp.re,
    "im": sp.im,
    "conjugate": sp.conjugate,
    "arg": sp.arg,
    "floor": sp.floor,
    "ceiling": sp.ceiling,
    "Min": sp.Min,
    "Max": sp.Max,
    # Special functions and combinatorics
    "gamma": sp.gamma,
    "factorial": sp.factorial,
    "binomial": sp.binomial,
    "erf": sp.erf,
    "erfc": sp.erfc,
    "besselj": sp.besselj,
    "bessely": sp.bessely,
    "besseli": sp.besseli,
    "besselk": sp.besselk,
    "legendre": sp.legendre,
    "hermite": sp.hermite,
    "DiracDelta": sp.DiracDelta,
    "Heaviside": sp.Heaviside,
    "Piecewise": sp.Piecewise,
    "KroneckerDelta": sp.KroneckerDelta,
    "LeviCivita": sp.LeviCivita,
    # Calculus and discrete operators
    "diff": sp.diff,
    "Derivative": sp.Derivative,
    "Integral": sp.Integral,
    "Sum": sp.Sum,
    "Product": sp.Product,
    "Limit": sp.Limit,
    "O": sp.Order,
    "Subs": sp.Subs,
    "subs": _subs,
    # Linear algebra and continuum mechanics
    "Matrix": sp.Matrix,
    "eye": lambda n: sp.eye(_to_int(n, "eye size")),
    "zeros": lambda *dims: sp.zeros(*(_to_int(d, "zeros dimension") for d in dims)),
    "ones": lambda *dims: sp.ones(*(_to_int(d, "ones dimension") for d in dims)),
    "diag": sp.diag,
    "transpose": lambda m: sp.Matrix(m).T,
    "adjoint": lambda m: sp.Matrix(m).H,
    "det": lambda m: sp.Matrix(m).det(),
    "inv": lambda m: sp.Matrix(m).inv(),
    "trace": sp.trace,
    "tr": sp.trace,
    "dot": _dot,
    "cross": _cross,
    "outer": _outer,
    "norm": _norm,
    "sym_part": _sym_part,
    "skew_part": _skew_part,
    "dev_part": _dev_part,
    "double_contraction": _double_contraction,
    "invariants": _invariants,
    # Numbers, relations, logic, sets
    "Rational": sp.Rational,
    "Float": sp.Float,
    "Integer": sp.Integer,
    "Eq": lambda a, b: sp.Eq(a, b, evaluate=False),
    "Ne": lambda a, b: sp.Ne(a, b, evaluate=False),
    "Gt": lambda a, b: sp.Gt(a, b, evaluate=False),
    "Ge": lambda a, b: sp.Ge(a, b, evaluate=False),
    "Lt": lambda a, b: sp.Lt(a, b, evaluate=False),
    "Le": lambda a, b: sp.Le(a, b, evaluate=False),
    "And": sp.And,
    "Or": sp.Or,
    "Not": sp.Not,
    "Implies": sp.Implies,
    "Equivalent": sp.Equivalent,
    "Interval": sp.Interval,
    "FiniteSet": sp.FiniteSet,
    "Union": sp.Union,
    "Intersection": sp.Intersection,
    "Complement": sp.Complement,
}

CONSTANTS = {
    "pi": sp.pi,
    "E": sp.E,
    "I": sp.I,
    "oo": sp.oo,
    "zoo": sp.zoo,
    "EulerGamma": sp.EulerGamma,
    "GoldenRatio": sp.GoldenRatio,
    "Catalan": sp.Catalan,
    "True": sp.true,
    "False": sp.false,
    "EmptySet": sp.S.EmptySet,
    "Reals": sp.S.Reals,
    "Complexes": sp.S.Complexes,
    "Integers": sp.S.Integers,
    "Naturals": sp.S.Naturals,
}

RELATIONS = {
    ast.Lt: sp.Lt,
    ast.LtE: sp.Le,
    ast.Gt: sp.Gt,
    ast.GtE: sp.Ge,
    ast.Eq: sp.Eq,
    ast.NotEq: sp.Ne,
}


class Parser:
    def __init__(self, symbols=None):
        self.specs = symbols or {}
        self.symbols = {}
        self.requirements = set()
        for name, spec in self.specs.items():
            self._name(name)
            props = spec.get("properties", {})
            if spec.get("kind") == "function":
                self.symbols[name] = sp.Function(name, **props) if props else sp.Function(name)
            else:
                self.symbols[name] = sp.Symbol(name, **props)

    @staticmethod
    def _name(name):
        if not re.fullmatch(r"[^\W\d]\w{0,63}", name, re.UNICODE) or name.startswith("_"):
            raise MathInputError("Use a public mathematical identifier of at most 64 characters")

    def symbol(self, name):
        self._name(name)
        if name not in self.symbols:
            self.symbols[name] = sp.Symbol(name)
        value = self.symbols[name]
        if not isinstance(value, sp.Symbol):
            raise MathInputError(f"{name} is declared as a function, not a scalar variable")
        return value

    def parse(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_EXPRESSION_LENGTH:
            raise MathInputError(f"Expression must contain 1 to {MAX_EXPRESSION_LENGTH} characters")
        normalized = text.replace("^", "**")
        try:
            tree = ast.parse(normalized, mode="eval")
        except (SyntaxError, RecursionError) as error:
            raise MathInputError("Use explicit math syntax, e.g. Eq(diff(y(t),t),-k*y(t))") from error
        if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
            raise MathInputError(f"Expression exceeds the {MAX_AST_NODES}-node input budget")
        prev_source = getattr(self, "_source", None)
        self._source = normalized
        try:
            return self._node(tree.body)
        finally:
            self._source = prev_source

    def _index_arg(self, node):
        if isinstance(node, ast.Slice):
            start = None if node.lower is None else _to_int(self._node(node.lower), "slice start")
            stop = None if node.upper is None else _to_int(self._node(node.upper), "slice stop")
            step = None if node.step is None else _to_int(self._node(node.step), "slice step")
            return slice(start, stop, step)
        return _to_int(self._node(node), "index")

    def _node(self, node):
        if isinstance(node, ast.Constant):
            if type(node.value) is bool:
                return sp.true if node.value else sp.false
            if type(node.value) is int:
                raw = str(node.value)
                if len(raw) > 200:
                    raise MathInputError("Numeric literal exceeds input budget")
                return sp.Integer(node.value)
            if type(node.value) is float:
                source = getattr(self, "_source", None)
                raw = ast.get_source_segment(source, node) if source else None
                raw = raw.strip().replace("_", "") if raw else str(node.value)
                if len(raw) > 200:
                    raise MathInputError("Numeric literal exceeds input budget")
                mantissa, sep, exp_part = raw.lower().partition("e")
                if sep:
                    try:
                        exp_int = int(exp_part)
                    except ValueError:
                        exp_int = 0
                    if abs(exp_int) > MAX_EXPONENT_MAGNITUDE:
                        sig = max(15, len(mantissa.replace(".", "").lstrip("0")))
                        return sp.Float(raw, sig)
                return sp.Rational(raw)
        if isinstance(node, ast.Name):
            if node.id in CONSTANTS and node.id not in self.specs:
                return CONSTANTS[node.id]
            if self.specs.get(node.id, {}).get("kind") == "function":
                return self.symbols[node.id]
            return self.symbol(node.id)
        if isinstance(node, (ast.List, ast.Tuple)):
            if len(node.elts) > MAX_LIST_LENGTH:
                raise MathInputError("List exceeds input budget")
            values = [self._node(item) for item in node.elts]
            return values if isinstance(node, ast.List) else tuple(values)
        if isinstance(node, ast.Set):
            if len(node.elts) > MAX_LIST_LENGTH:
                raise MathInputError("Set exceeds input budget")
            return sp.FiniteSet(*(self._node(item) for item in node.elts))
        if isinstance(node, ast.Attribute):
            target = self._node(node.value)
            if isinstance(target, sp.MatrixBase) and node.attr in {"T", "H"}:
                return getattr(target, node.attr)
            raise MathInputError("Only matrix .T and .H attributes are allowed")
        if isinstance(node, ast.Subscript):
            target = self._node(node.value)
            if not isinstance(target, (sp.MatrixBase, list, tuple)):
                raise MathInputError("Subscripting is supported on matrices and lists only")
            if isinstance(node.slice, ast.Tuple):
                key = tuple(self._index_arg(item) for item in node.slice.elts)
            else:
                key = self._index_arg(node.slice)
            return target[key]
        if isinstance(node, ast.Compare) and node.ops:
            operands = [self._node(node.left)] + [self._node(item) for item in node.comparators]
            parts = []
            for left, op, right in zip(operands, node.ops, operands[1:]):
                relation = RELATIONS.get(type(op))
                if relation is None:
                    raise MathInputError("Unsupported comparison operator")
                parts.append(relation(left, right, evaluate=False))
            return parts[0] if len(parts) == 1 else sp.And(*parts)
        if isinstance(node, ast.UnaryOp):
            value = self._node(node.operand)
            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, ast.Invert):
                return sp.Not(value)
        if isinstance(node, ast.BinOp):
            left, right = self._node(node.left), self._node(node.right)
            has_matrix = isinstance(left, sp.MatrixBase) or isinstance(right, sp.MatrixBase)
            if isinstance(node.op, ast.Add):
                return left + right if has_matrix else sp.Add(left, right, evaluate=False)
            if isinstance(node.op, ast.Sub):
                return left - right if has_matrix else sp.Add(left, -right, evaluate=False)
            if isinstance(node.op, ast.Mult):
                return left * right if has_matrix else sp.Mul(left, right, evaluate=False)
            if isinstance(node.op, ast.Div):
                if isinstance(right, sp.MatrixBase):
                    raise MathInputError("Matrix division is ambiguous; use inv(B) explicitly")
                if getattr(right, "free_symbols", None):
                    self.requirements.add(f"Ne({right}, 0)")
                if has_matrix:
                    return left / right
                return sp.Mul(left, sp.Pow(right, -1, evaluate=False), evaluate=False)
            if isinstance(node.op, ast.Pow):
                if (
                    isinstance(right, sp.Basic)
                    and right.is_number
                    and (not right.is_finite or abs(right) > MAX_EXPONENT_MAGNITUDE)
                ):
                    raise MathInputError(
                        f"Numeric exponent magnitude must not exceed {MAX_EXPONENT_MAGNITUDE}"
                    )
                if not has_matrix and isinstance(right, sp.Basic) and right.is_negative and left.free_symbols:
                    self.requirements.add(f"Ne({left}, 0)")
                if has_matrix:
                    return left**right
                return sp.Pow(left, right, evaluate=False)
            if isinstance(node.op, ast.BitAnd):
                return sp.And(left, right)
            if isinstance(node.op, ast.BitOr):
                return sp.Or(left, right)
        if isinstance(node, ast.Call) and not node.keywords:
            if isinstance(node.func, ast.Attribute) and node.func.attr == "subs":
                target = self._node(node.func.value)
                if not isinstance(target, (sp.Basic, sp.MatrixBase)):
                    raise MathInputError("subs is only allowed on mathematical expressions")
                arguments = [self._node(arg) for arg in node.args]
                return _subs(target, *arguments)
            if isinstance(node.func, ast.Name):
                name = node.func.id
                arguments = [self._node(arg) for arg in node.args]
                if len(arguments) > MAX_FUNCTION_ARGS:
                    raise MathInputError("Function argument budget exceeded")
                if name == "Matrix":
                    matrix = sp.Matrix(*arguments)
                    if matrix.rows * matrix.cols > MAX_MATRIX_ENTRIES:
                        raise MathInputError(f"Matrix exceeds {MAX_MATRIX_ENTRIES} entries")
                    return matrix
                if name in FUNCTIONS:
                    if (
                        name in {"log", "ln"}
                        and arguments
                        and getattr(arguments[0], "is_real", False)
                        and getattr(arguments[0], "free_symbols", None)
                    ):
                        self.requirements.add(f"Gt({arguments[0]}, 0)")
                    if (
                        name == "sqrt"
                        and arguments
                        and getattr(arguments[0], "is_real", False)
                        and getattr(arguments[0], "free_symbols", None)
                    ):
                        self.requirements.add(f"Ge({arguments[0]}, 0)")
                    result = FUNCTIONS[name](*arguments)
                    if isinstance(result, sp.MatrixBase) and result.rows * result.cols > MAX_MATRIX_ENTRIES:
                        raise MathInputError(f"Matrix exceeds {MAX_MATRIX_ENTRIES} entries")
                    return result
                if self.specs.get(name, {}).get("kind") == "function":
                    return self.symbols[name](*arguments)
                raise MathInputError(f"Unknown function {name}; declare mathematical functions in context")
        raise MathInputError("Only mathematical expressions, lists and approved function calls are allowed")
