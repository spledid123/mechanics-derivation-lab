"""Bounded Z3 SMT translation and nonlinear real arithmetic checking."""

from __future__ import annotations

import sympy as sp

from math_agent.parsing import MathInputError, Parser

try:
    import z3
except ImportError:  # pragma: no cover - optional runtime guard
    z3 = None

SUPPORTED_Q_RELATIONS = {
    "positive": lambda e: sp.Gt(e, 0, evaluate=False),
    "negative": lambda e: sp.Lt(e, 0, evaluate=False),
    "nonnegative": lambda e: sp.Ge(e, 0, evaluate=False),
    "nonpositive": lambda e: sp.Le(e, 0, evaluate=False),
    "nonzero": lambda e: sp.Ne(e, 0, evaluate=False),
    "zero": lambda e: sp.Eq(e, 0, evaluate=False),
}

CONST_INTERVALS = {
    sp.pi: ("314159265358/100000000000", "314159265359/100000000000"),
    sp.E: ("271828182845/100000000000", "271828182846/100000000000"),
    sp.EulerGamma: ("57721566490/100000000000", "57721566491/100000000000"),
    sp.GoldenRatio: ("161803398874/100000000000", "161803398875/100000000000"),
}


class SMTUnsupportedError(ValueError):
    """Raised when a SymPy expression falls outside the supported Z3 fragment."""


class _Translator:
    def __init__(self, symbol_specs: dict | None = None):
        self.specs = symbol_specs or {}
        self.vars: dict[str, object] = {}
        self.extra_constraints: list = []
        self.unencoded_premises: list[str] = []
        self._aux_counter = 0

    def _fresh_real(self, prefix: str = "_aux"):
        self._aux_counter += 1
        return z3.Real(f"{prefix}_{self._aux_counter}")

    def _symbol(self, sym: sp.Symbol):
        name = str(sym)
        if name in self.vars:
            return self.vars[name]
        spec = self.specs.get(name, {})
        props = spec.get("properties", {})
        if props.get("real") is False or sym.is_real is False:
            raise SMTUnsupportedError(f"Explicitly non-real symbol '{name}' is outside real SMT fragment")
        if props.get("complex") is True and props.get("real") is not True and sym.is_real is not True:
            raise SMTUnsupportedError(
                f"Complex symbol '{name}' without real=True is outside real SMT fragment"
            )
        if props.get("infinite") is True or props.get("finite") is False or sym.is_finite is False:
            raise SMTUnsupportedError(f"Non-finite symbol '{name}' is outside finite real SMT fragment")
        is_int = bool(props.get("integer") is True or sym.is_integer is True)
        var = z3.Int(name) if is_int else z3.Real(name)
        self.vars[name] = var
        # Encode intrinsic SymPy/spec properties (both positive and explicit False flags)
        if props.get("positive") is True or sym.is_positive is True:
            self.extra_constraints.append(var > 0)
        elif props.get("positive") is False:
            self.extra_constraints.append(var <= 0)
        if props.get("negative") is True or sym.is_negative is True:
            self.extra_constraints.append(var < 0)
        elif props.get("negative") is False:
            self.extra_constraints.append(var >= 0)
        if props.get("nonnegative") is True or sym.is_nonnegative is True:
            self.extra_constraints.append(var >= 0)
        elif props.get("nonnegative") is False:
            self.extra_constraints.append(var < 0)
        if props.get("nonpositive") is True or sym.is_nonpositive is True:
            self.extra_constraints.append(var <= 0)
        elif props.get("nonpositive") is False:
            self.extra_constraints.append(var > 0)
        if props.get("nonzero") is True or sym.is_nonzero is True or props.get("zero") is False:
            self.extra_constraints.append(var != 0)
        if props.get("zero") is True or sym.is_zero is True or props.get("nonzero") is False:
            self.extra_constraints.append(var == 0)
        if is_int:
            if props.get("even") is True or props.get("odd") is False:
                self.extra_constraints.append(var % 2 == 0)
            if props.get("odd") is True or props.get("even") is False:
                self.extra_constraints.append(var % 2 != 0)
        else:
            for unsupported_flag in ("integer", "even", "odd", "rational", "irrational"):
                if unsupported_flag in props:
                    self.unencoded_premises.append(f"{name}.{unsupported_flag}={props[unsupported_flag]}")
        return var

    def to_arith(self, expr: sp.Basic):
        if expr is sp.S.Zero:
            return z3.RealVal(0)
        if expr is sp.S.One:
            return z3.RealVal(1)
        if expr is sp.S.NegativeOne:
            return z3.RealVal(-1)
        if isinstance(expr, sp.Integer):
            return z3.RealVal(int(expr))
        if isinstance(expr, sp.Rational):
            return z3.Q(int(expr.p), int(expr.q))
        if isinstance(expr, sp.Float):
            return z3.RealVal(str(expr))
        if expr in CONST_INTERVALS:
            key = f"__const_{expr}"
            if key not in self.vars:
                lo_s, hi_s = CONST_INTERVALS[expr]
                var = z3.Real(key)
                self.vars[key] = var
                lo_p, lo_q = map(int, lo_s.split("/"))
                hi_p, hi_q = map(int, hi_s.split("/"))
                self.extra_constraints.append(var > z3.Q(lo_p, lo_q))
                self.extra_constraints.append(var < z3.Q(hi_p, hi_q))
            return self.vars[key]
        if isinstance(expr, sp.Symbol):
            v = self._symbol(expr)
            return z3.ToReal(v) if z3.is_int(v) else v
        if isinstance(expr, sp.Add):
            acc = self.to_arith(expr.args[0])
            for arg in expr.args[1:]:
                acc = acc + self.to_arith(arg)
            return acc
        if isinstance(expr, sp.Mul):
            acc = self.to_arith(expr.args[0])
            for arg in expr.args[1:]:
                acc = acc * self.to_arith(arg)
            return acc
        if isinstance(expr, sp.Pow):
            base, exp = expr.args
            if isinstance(exp, sp.Integer):
                n = int(exp)
                b = self.to_arith(base)
                if n == 0:
                    return z3.RealVal(1)
                if n > 0:
                    if n > 20:
                        raise SMTUnsupportedError(f"Exponent {n} exceeds SMT polynomial degree limit 20")
                    out = b
                    for _ in range(n - 1):
                        out = out * b
                    return out
                if -n > 20:
                    raise SMTUnsupportedError(f"Negative exponent {n} exceeds SMT limit")
                self.extra_constraints.append(b != 0)
                denom = b
                for _ in range(-n - 1):
                    denom = denom * b
                return z3.RealVal(1) / denom
            if isinstance(exp, sp.Rational) and int(exp.q) == 2 and abs(int(exp.p)) <= 10:
                b = self.to_arith(base)
                root = self._fresh_real("_sqrt")
                self.extra_constraints.append(b >= 0)
                self.extra_constraints.append(root >= 0)
                self.extra_constraints.append(root * root == b)
                p = int(exp.p)
                if p > 0:
                    out = root
                    for _ in range(p - 1):
                        out = out * root
                    return out
                self.extra_constraints.append(root != 0)
                denom = root
                for _ in range(-p - 1):
                    denom = denom * root
                return z3.RealVal(1) / denom
            raise SMTUnsupportedError(f"Unsupported power expression for Z3: {expr}")
        if isinstance(expr, sp.Abs):
            inner = self.to_arith(expr.args[0])
            return z3.If(inner >= 0, inner, -inner)
        if isinstance(expr, sp.Min):
            cur = self.to_arith(expr.args[0])
            for arg in expr.args[1:]:
                nxt = self.to_arith(arg)
                cur = z3.If(nxt < cur, nxt, cur)
            return cur
        if isinstance(expr, sp.Max):
            cur = self.to_arith(expr.args[0])
            for arg in expr.args[1:]:
                nxt = self.to_arith(arg)
                cur = z3.If(nxt > cur, nxt, cur)
            return cur
        raise SMTUnsupportedError(f"Unsupported arithmetic term for Z3: {type(expr).__name__}({expr})")

    def to_bool(self, expr: sp.Basic):
        if expr is sp.true or expr is True:
            return z3.BoolVal(True)
        if expr is sp.false or expr is False:
            return z3.BoolVal(False)
        if isinstance(expr, sp.Equality):
            return self.to_arith(expr.lhs) == self.to_arith(expr.rhs)
        if isinstance(expr, sp.Unequality):
            return self.to_arith(expr.lhs) != self.to_arith(expr.rhs)
        if isinstance(expr, sp.StrictLessThan):
            return self.to_arith(expr.lhs) < self.to_arith(expr.rhs)
        if isinstance(expr, sp.LessThan):
            return self.to_arith(expr.lhs) <= self.to_arith(expr.rhs)
        if isinstance(expr, sp.StrictGreaterThan):
            return self.to_arith(expr.lhs) > self.to_arith(expr.rhs)
        if isinstance(expr, sp.GreaterThan):
            return self.to_arith(expr.lhs) >= self.to_arith(expr.rhs)
        if isinstance(expr, sp.And):
            return z3.And(*(self.to_bool(arg) for arg in expr.args))
        if isinstance(expr, sp.Or):
            return z3.Or(*(self.to_bool(arg) for arg in expr.args))
        if isinstance(expr, sp.Not):
            return z3.Not(self.to_bool(expr.args[0]))
        if isinstance(expr, sp.Implies):
            return z3.Implies(self.to_bool(expr.args[0]), self.to_bool(expr.args[1]))
        if isinstance(expr, sp.Equivalent):
            parts = [self.to_bool(arg) for arg in expr.args]
            acc = parts[0] == parts[1]
            for nxt in parts[2:]:
                acc = z3.And(acc, parts[0] == nxt)
            return acc
        raise SMTUnsupportedError(f"Unsupported boolean/relational expression for Z3: {expr}")


def _extract_model(model, user_vars: dict[str, object]) -> dict[str, str]:
    out = {}
    for name, var in sorted(user_vars.items()):
        if name.startswith("_"):
            continue
        val = model.eval(var, model_completion=True)
        if hasattr(val, "as_decimal"):
            out[name] = str(val)
        else:
            out[name] = str(val)
    return out


def _collect_assumptions(
    translator: _Translator,
    parser: Parser,
    context: dict,
    extra_assumptions: list[str] | None,
    target_syms: set[sp.Symbol],
) -> tuple[list, list[str]]:
    raw_constraints = list(context.get("constraints", [])) + list(extra_assumptions or [])
    parsed_pairs = [(text, parser.parse(text)) for text in raw_constraints]
    # Keep constraints connected to target_syms (and any standalone constraints if target_syms is empty)
    relevant = set(target_syms)
    if relevant:
        changed = True
        while changed:
            changed = False
            for _, c in parsed_pairs:
                c_syms = getattr(c, "free_symbols", set())
                if c_syms & relevant and not c_syms <= relevant:
                    relevant |= c_syms
                    changed = True
        selected = [(text, c) for text, c in parsed_pairs if getattr(c, "free_symbols", set()) & relevant]
    else:
        selected = parsed_pairs

    z3_assumptions = []
    skipped = []
    for sym in sorted(relevant, key=str):
        try:
            translator._symbol(sym)
        except SMTUnsupportedError as exc:
            skipped.append(f"symbol {sym}: {exc}")
    for text, c in selected:
        try:
            z3_assumptions.append(translator.to_bool(c))
        except SMTUnsupportedError:
            # Dropping an unsupported premise is sound for unsat/proof, NOT for sat/counterexample.
            skipped.append(text)
    return z3_assumptions, skipped


def smt_check(
    expr: sp.Basic,
    parser: Parser,
    context: dict,
    mode: str = "prove",
    extra_assumptions: list[str] | None = None,
    timeout_ms: int = 5000,
) -> dict:
    """Check a SymPy relational/boolean formula using Z3 SMT (QF_NRA / general solver)."""
    if z3 is None:
        raise MathInputError("z3-solver is not installed in this environment")
    if mode not in {"prove", "sat"}:
        raise MathInputError("smt_check mode must be 'prove' or 'sat'")
    if type(timeout_ms) is not int or not 100 <= timeout_ms <= 15000:
        raise MathInputError("timeout_ms must be an integer between 100 and 15000")

    translator = _Translator(context.get("symbols", {}))
    try:
        z3_target = translator.to_bool(expr)
    except SMTUnsupportedError as exc:
        return {"status": "unresolved", "engine": "z3", "reason": str(exc)}

    target_syms = getattr(expr, "free_symbols", set())
    z3_assumptions, skipped_constraints = _collect_assumptions(
        translator, parser, context, extra_assumptions, target_syms
    )
    dropped_premises = skipped_constraints + list(translator.unencoded_premises)
    all_assumptions = list(translator.extra_constraints) + z3_assumptions

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    for item in all_assumptions:
        solver.add(item)

    if mode == "sat":
        solver.add(z3_target)
        res = solver.check()
        if res == z3.sat:
            if dropped_premises:
                return {
                    "status": "unresolved",
                    "engine": "z3",
                    "reason": "Cannot certify satisfiability because some premises were not encoded in Z3.",
                    "dropped_premises": dropped_premises,
                }
            return {
                "status": "satisfiable",
                "engine": "z3",
                "model": _extract_model(solver.model(), translator.vars),
                "scope": "Exact Z3 model satisfying target and declared context constraints.",
            }
        if res == z3.unsat:
            return {
                "status": "unsatisfiable",
                "engine": "z3",
                "scope": "Z3 proved no assignment satisfies target together with declared constraints.",
            }
        return {"status": "unresolved", "engine": "z3", "reason": solver.reason_unknown()}

    # mode == "prove": first verify context assumptions are not vacuously inconsistent
    base_res = solver.check()
    if base_res == z3.unsat:
        return {
            "status": "unresolved",
            "engine": "z3",
            "reason": "Declared assumptions/constraints are mutually inconsistent (vacuously unsat).",
        }

    solver.push()
    solver.add(z3.Not(z3_target))
    neg_res = solver.check()
    if neg_res == z3.unsat:
        solver.pop()
        out = {
            "status": "proved",
            "engine": "z3",
            "method": "Z3 SMT nonlinear real arithmetic proof (unsat negation)",
            "scope": "Valid for all real/integer assignments satisfying declared properties and constraints.",
        }
        if dropped_premises:
            out["dropped_premises"] = dropped_premises
        return out
    if neg_res == z3.sat:
        model = _extract_model(solver.model(), translator.vars)
        solver.pop()
        if dropped_premises:
            return {
                "status": "unresolved",
                "engine": "z3",
                "reason": "Cannot certify counterexample because some premises were not encoded in Z3.",
                "dropped_premises": dropped_premises,
                "candidate_witness": model,
            }
        return {
            "status": "counterexample",
            "engine": "z3",
            "method": "Z3 SMT counterexample model",
            "witness": model,
            "scope": "Found an assignment satisfying declared constraints that violates the target.",
        }
    reason = solver.reason_unknown()
    solver.pop()
    return {"status": "unresolved", "engine": "z3", "reason": reason}


def z3_decide_relation(
    rel: sp.Basic,
    parser: Parser,
    context: dict,
    extra_assumptions: list[str] | None = None,
    timeout_ms: int = 3000,
) -> tuple[bool | None, dict]:
    """Tri-state decision (True / False / None) for a SymPy relation using Z3."""
    if z3 is None:
        return None, {"engine": "z3", "reason": "z3 not installed"}
    pos = smt_check(
        rel, parser, context, mode="prove", extra_assumptions=extra_assumptions, timeout_ms=timeout_ms
    )
    if pos["status"] == "proved":
        return True, pos
    neg = smt_check(
        sp.Not(rel), parser, context, mode="prove", extra_assumptions=extra_assumptions, timeout_ms=timeout_ms
    )
    if neg["status"] == "proved":
        return False, neg
    return None, {"positive_check": pos, "negative_check": neg}


def z3_decide_predicate(
    pred_name: str,
    expr: sp.Basic,
    parser: Parser,
    context: dict,
    extra_assumptions: list[str] | None = None,
    timeout_ms: int = 3000,
) -> tuple[bool | None, dict | None]:
    """Fallback for SymPy ask() using Z3 on real polynomial/rational predicates."""
    builder = SUPPORTED_Q_RELATIONS.get(pred_name)
    if builder is None or z3 is None:
        return None, None
    rel = builder(expr)
    return z3_decide_relation(
        rel, parser, context, extra_assumptions=extra_assumptions, timeout_ms=timeout_ms
    )
