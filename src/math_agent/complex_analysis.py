"""Complex analysis: pole/singularity classification, residues, and residue-theorem contour integrals."""

from __future__ import annotations

import contextlib

import mpmath
import sympy as sp

from math_agent.parsing import MathInputError
from math_agent.smt import z3_decide_relation


def _eval_sign(expr: sp.Basic, assumptions, parser, context) -> int | None:
    """Return +1 (>0), 0 (==0), -1 (<0), or None if undecided."""
    simplified = sp.simplify(sp.expand_complex(expr))
    if simplified.is_zero is True:
        return 0
    if simplified.is_positive is True:
        return 1
    if simplified.is_negative is True:
        return -1
    if simplified.is_number:
        with contextlib.suppress(Exception):
            val = complex(simplified.evalf(30))
            if abs(val.imag) < 1e-20:
                if abs(val.real) < 1e-20:
                    return 0
                return 1 if val.real > 0 else -1
    if assumptions is not True:
        with contextlib.suppress(Exception):
            if sp.ask(sp.Q.zero(simplified), assumptions) is True:
                return 0
            if sp.ask(sp.Q.positive(simplified), assumptions) is True:
                return 1
            if sp.ask(sp.Q.negative(simplified), assumptions) is True:
                return -1
    # Fall back to Z3 SMT on real expressions
    if not simplified.has(sp.I):
        if z3_decide_relation(sp.Eq(simplified, 0, evaluate=False), parser, context)[0] is True:
            return 0
        if z3_decide_relation(sp.Gt(simplified, 0, evaluate=False), parser, context)[0] is True:
            return 1
        if z3_decide_relation(sp.Lt(simplified, 0, evaluate=False), parser, context)[0] is True:
            return -1
    return None


def _real_imag(point: sp.Basic) -> tuple[sp.Basic, sp.Basic]:
    expanded = sp.expand_complex(point)
    re_part, im_part = expanded.as_real_imag()
    return sp.simplify(re_part), sp.simplify(im_part)


def _find_branch_hints(expr: sp.Basic, var: sp.Symbol) -> list[str]:
    hints = []
    for sub in expr.atoms(sp.log):
        if sub.args[0].has(var):
            hints.append(f"log({sub.args[0]}) has a branch point where {sub.args[0]} = 0")
    for sub in expr.atoms(sp.Pow):
        base, exp = sub.args
        if base.has(var) and exp.is_number and not exp.is_integer:
            hints.append(f"({base})**({exp}) has a branch point where {base} = 0")
    return sorted(set(hints))


def _dedupe_points(points: list[sp.Basic]) -> list[sp.Basic]:
    unique = []
    for pt in points:
        pt_s = sp.simplify(pt)
        if any(sp.simplify(pt_s - prev) == 0 for prev in unique):
            continue
        unique.append(pt_s)
    return unique


def _candidate_singularities(
    expr: sp.Basic, var: sp.Symbol, domain: sp.Set
) -> tuple[list[sp.Basic], list[str]]:
    """Collect candidate isolated finite singularities and any infinite/symbolic sets."""
    points = []
    symbolic_sets = []
    # 1. SymPy built-in singularities
    with contextlib.suppress(Exception):
        sings = sp.singularities(expr, var, domain)
        if isinstance(sings, sp.FiniteSet):
            points.extend(list(sings))
        elif sings is not sp.S.EmptySet:
            if isinstance(sings, sp.Union):
                for part in sings.args:
                    if isinstance(part, sp.FiniteSet):
                        points.extend(list(part))
                    else:
                        symbolic_sets.append(str(part))
            else:
                symbolic_sets.append(str(sings))

    # 2. Explicit denominator roots via together/fraction + solve (handles parametric denominators)
    with contextlib.suppress(Exception):
        _, den = sp.fraction(sp.together(expr))
        if den.has(var):
            sol = sp.solveset(den, var, domain)
            if isinstance(sol, sp.FiniteSet):
                points.extend(list(sol))
            elif isinstance(sol, sp.Union):
                for part in sol.args:
                    if isinstance(part, sp.FiniteSet):
                        points.extend(list(part))
                    else:
                        symbolic_sets.append(str(part))
            elif sol is not sp.S.EmptySet:
                # Fall back to sp.solve for parametric polynomials where solveset returns ConditionSet
                try:
                    raw = sp.solve(den, var)
                    if isinstance(raw, list) and raw:
                        for item in raw:
                            if domain == sp.S.Reals and item.is_real is False:
                                continue
                            points.append(item)
                    else:
                        symbolic_sets.append(str(sol))
                except Exception:  # noqa: BLE001
                    symbolic_sets.append(str(sol))

    return _dedupe_points(points), sorted(set(symbolic_sets))


def classify_singularity(expr: sp.Basic, var: sp.Symbol, point: sp.Basic) -> dict:
    """Classify an isolated finite singularity via local shifted expansion."""
    w = sp.Dummy("w")
    shifted = expr.subs(var, point + w)
    with contextlib.suppress(Exception):
        lead = shifted.as_leading_term(w)
        if lead.has(sp.log(w)):
            return {"point": str(point), "latex": sp.latex(point), "kind": "branch_point", "order": None}
        # Extract leading power of w
        _, exp = lead.as_coeff_exponent(w)
        if exp.is_integer:
            order = -int(exp)
            if order > 0:
                return {"point": str(point), "latex": sp.latex(point), "kind": "pole", "order": order}
            return {"point": str(point), "latex": sp.latex(point), "kind": "removable", "order": 0}
        if exp.is_number:
            return {"point": str(point), "latex": sp.latex(point), "kind": "branch_point", "order": None}

    # Fallback: try Laurent series or check essential singularity
    try:
        ser = sp.series(shifted, w, 0, n=1).removeO()
        if ser.has(sp.exp(1 / w)) or ser.has(sp.sin(1 / w)) or ser.has(sp.cos(1 / w)):
            return {"point": str(point), "latex": sp.latex(point), "kind": "essential", "order": None}
        if ser.is_finite is False:
            return {"point": str(point), "latex": sp.latex(point), "kind": "essential", "order": None}
    except Exception:  # noqa: BLE001
        return {"point": str(point), "latex": sp.latex(point), "kind": "essential_or_branch", "order": None}
    return {"point": str(point), "latex": sp.latex(point), "kind": "unknown", "order": None}


def _classify_point_region(
    point: sp.Basic, contour: str, center: sp.Basic, radius: sp.Basic | None, assumptions, parser, context
) -> tuple[str, str]:
    """Return (location, condition_str) where location in {'inside', 'boundary', 'outside', 'undecided'}."""
    re_p, im_p = _real_imag(point)
    if contour == "upper_half_plane":
        s = _eval_sign(im_p, assumptions, parser, context)
        if s == 1:
            return "inside", f"Im({point}) = {im_p} > 0"
        if s == 0:
            return "boundary", f"Im({point}) = {im_p} = 0 (on real axis)"
        if s == -1:
            return "outside", f"Im({point}) = {im_p} < 0"
        return "undecided", f"Requires sign of Im({point}) = {im_p}"
    if contour == "lower_half_plane":
        s = _eval_sign(im_p, assumptions, parser, context)
        if s == -1:
            return "inside", f"Im({point}) = {im_p} < 0"
        if s == 0:
            return "boundary", f"Im({point}) = {im_p} = 0 (on real axis)"
        if s == 1:
            return "outside", f"Im({point}) = {im_p} > 0"
        return "undecided", f"Requires sign of Im({point}) = {im_p}"
    if contour in {"unit_circle", "disk"}:
        re_c, im_c = _real_imag(center)
        rad = sp.Integer(1) if contour == "unit_circle" else radius
        diff = sp.simplify((re_p - re_c) ** 2 + (im_p - im_c) ** 2 - rad**2)
        s = _eval_sign(diff, assumptions, parser, context)
        if s == -1:
            return "inside", f"|{point} - {center}| < {rad}"
        if s == 0:
            return "boundary", f"|{point} - {center}| = {rad}"
        if s == 1:
            return "outside", f"|{point} - {center}| > {rad}"
        return "undecided", f"Requires sign of ({diff}) relative to 0"
    return "inside", "explicit"


def find_singularities(
    expr: sp.Basic,
    var: sp.Symbol,
    region: str,
    center: sp.Basic,
    radius: sp.Basic | None,
    assumptions,
    parser,
    context,
) -> dict:
    """Find and classify singularities of expr with respect to var in the requested region."""
    domain = sp.S.Reals if region == "real" else sp.S.Complexes
    points, symbolic_sets = _candidate_singularities(expr, var, domain)
    branch_hints = _find_branch_hints(expr, var)

    classified = []
    filtered_points = []
    for pt in points:
        info = classify_singularity(expr, var, pt)
        if region in {"upper_half_plane", "lower_half_plane", "unit_circle", "disk"}:
            loc, cond = _classify_point_region(pt, region, center, radius, assumptions, parser, context)
            info["location"] = loc
            info["condition"] = cond
            if loc in {"inside", "boundary", "undecided"}:
                classified.append(info)
                if loc == "inside":
                    filtered_points.append(pt)
        else:
            info["location"] = "in_domain"
            classified.append(info)
            filtered_points.append(pt)

    return {
        "region": region,
        "singularities": classified,
        "points": filtered_points,
        "symbolic_sets": symbolic_sets,
        "branch_point_hints": branch_hints,
    }


def compute_residue(expr: sp.Basic, var: sp.Symbol, point: sp.Basic) -> dict:
    """Compute Res(expr, var = point) and local pole classification."""
    info = classify_singularity(expr, var, point)
    res = sp.simplify(sp.residue(expr, var, point))
    return {"residue": res, "singularity": info}


def verify_residue_laurent(
    expr: sp.Basic,
    var: sp.Symbol,
    point: sp.Basic,
    claimed: sp.Basic,
    residual_fn,
) -> dict:
    """Cross-verify Res(expr, point) via Laurent series (z - z0)^(-1) coefficient and pole limit formula."""
    w = sp.Dummy("w")
    shifted = expr.subs(var, point + w)
    # Method 1: Laurent series coefficient of w^(-1)
    with contextlib.suppress(Exception):
        ser = sp.series(shifted, w, 0, n=1).removeO()
        laurent_coeff = sp.simplify(sp.expand(ser).coeff(w, -1))
        check = residual_fn(claimed, laurent_coeff)
        if check["status"] == "symbolically_checked":
            check["method"] = "Laurent series coefficient of (z - z0)^(-1)"
            return check
        if check["status"] == "counterexample":
            check["method"] = "Laurent series coefficient mismatch"
            return check

    # Method 2: Order-m pole limit formula
    info = classify_singularity(expr, var, point)
    if info["kind"] == "pole" and isinstance(info["order"], int) and info["order"] >= 1:
        m = info["order"]
        with contextlib.suppress(Exception):
            g = sp.simplify(w**m * shifted)
            dg = sp.diff(g, w, m - 1) if m > 1 else g
            limit_val = sp.limit(dg, w, 0) / sp.factorial(m - 1)
            check = residual_fn(claimed, limit_val)
            if check["status"] == "symbolically_checked":
                check["method"] = f"order-{m} pole limit formula"
                return check

    return {"status": "unresolved", "reason": "Could not independently confirm residue via Laurent expansion"}


def _check_big_arc_decay(expr: sp.Basic, var: sp.Symbol, contour: str, assumptions) -> dict:
    """Heuristically check R * f(R*exp(I*theta)) -> 0 as R -> oo for semicircular contours."""
    r = sp.Dummy("R", positive=True)
    theta = sp.pi / 2 if contour == "upper_half_plane" else -sp.pi / 2
    try:
        probe = sp.limit(r * expr.subs(var, r * sp.exp(sp.I * theta)), r, sp.oo)
        if assumptions is not True:
            probe = sp.simplify(sp.refine(probe, assumptions))
        else:
            probe = sp.simplify(probe)
        if probe == 0:
            return {
                "status": "vanishes_on_probe_ray",
                "probe_limit": "0",
                "note": "R*f(R*exp(i*theta)) -> 0 along the vertical ray; confirm uniform decay or Jordan's lemma on the full arc.",
            }
        return {
            "status": "nonzero_or_undecided",
            "probe_limit": str(probe),
            "note": "Big-arc contribution may not vanish; contour integral value is for the closed contour only.",
        }
    except Exception:  # noqa: BLE001
        return {
            "status": "undecided",
            "probe_limit": None,
            "note": "Could not determine big-arc limit automatically.",
        }


def compute_contour_integral(
    expr: sp.Basic,
    var: sp.Symbol,
    contour: str,
    center: sp.Basic,
    radius: sp.Basic | None,
    orientation: str | None,
    explicit_poles: list[sp.Basic] | None,
    assumptions,
    parser,
    context,
) -> dict:
    """Evaluate oint_C expr dz using the Cauchy residue theorem."""
    valid_contours = {"upper_half_plane", "lower_half_plane", "unit_circle", "disk", "explicit_poles"}
    if contour not in valid_contours:
        raise MathInputError(f"contour must be one of {sorted(valid_contours)}")
    if contour == "disk" and radius is None:
        raise MathInputError("disk contour requires radius")
    if contour == "explicit_poles" and not explicit_poles:
        raise MathInputError("explicit_poles contour requires a non-empty poles list")

    default_orient = "cw" if contour == "lower_half_plane" else "ccw"
    orient = orientation or default_orient
    if orient not in {"ccw", "cw"}:
        raise MathInputError("orientation must be 'ccw' or 'cw'")
    sign = sp.Integer(1) if orient == "ccw" else sp.Integer(-1)

    branch_hints = _find_branch_hints(expr, var)
    enclosed = []
    boundary = []
    undecided = []
    symbolic_sets = []

    if contour == "explicit_poles":
        for pt in _dedupe_points(explicit_poles or []):
            info = classify_singularity(expr, var, pt)
            enclosed.append((pt, info))
    else:
        points, symbolic_sets = _candidate_singularities(expr, var, sp.S.Complexes)
        for pt in points:
            info = classify_singularity(expr, var, pt)
            if info["kind"] == "removable":
                continue
            loc, cond = _classify_point_region(pt, contour, center, radius, assumptions, parser, context)
            info["location"] = loc
            info["condition"] = cond
            if loc == "inside":
                enclosed.append((pt, info))
            elif loc == "boundary":
                boundary.append(info)
            elif loc == "undecided":
                undecided.append(info)

    pole_records = []
    residue_sum = sp.Integer(0)
    for pt, info in enclosed:
        r_val = sp.simplify(sp.residue(expr, var, pt))
        residue_sum += r_val
        pole_records.append(
            {
                "point": str(pt),
                "latex": sp.latex(pt),
                "kind": info["kind"],
                "order": info["order"],
                "residue": str(r_val),
                "residue_latex": sp.latex(r_val),
            }
        )

    total = sp.simplify(sign * 2 * sp.pi * sp.I * residue_sum)
    arc_check = None
    if contour in {"upper_half_plane", "lower_half_plane"}:
        arc_check = _check_big_arc_decay(expr, var, contour, assumptions)

    warnings = []
    if boundary:
        warnings.append(
            "Singularities lie on the contour boundary; standard residue theorem requires an indented contour / Cauchy principal value."
        )
    if undecided:
        warnings.append(
            "Some candidate poles could not be classified as inside/outside under current assumptions; add constraints to resolve them."
        )
    if symbolic_sets:
        warnings.append(f"Non-finite or unresolved singularity sets were encountered: {symbolic_sets}")
    if branch_hints:
        warnings.append(
            "Integrand contains multi-valued functions/branch points; verify contour avoids branch cuts."
        )

    return {
        "integral": total,
        "contour": contour,
        "orientation": orient,
        "center": str(center) if contour in {"unit_circle", "disk"} else None,
        "radius": str(sp.Integer(1) if contour == "unit_circle" else radius)
        if contour in {"unit_circle", "disk"}
        else None,
        "enclosed_poles": pole_records,
        "boundary_poles": boundary,
        "undecided_poles": undecided,
        "symbolic_sets": symbolic_sets,
        "branch_point_hints": branch_hints,
        "arc_check": arc_check,
        "warnings": warnings,
    }


def verify_contour_integral(
    expr: sp.Basic,
    var: sp.Symbol,
    params: dict,
    output: dict,
    claimed: sp.Basic,
    parser,
    residual_fn,
) -> dict:
    """Verify contour_integral via (1) per-pole Laurent residue checks and (2) independent mpmath numerical contour check when concrete."""
    val = output.get("value", {})
    if val.get("boundary_poles") or val.get("undecided_poles") or val.get("symbolic_sets"):
        return {
            "status": "unresolved",
            "reason": "Contour has boundary, undecided, or infinite/symbolic singularities; manual verification required.",
            "warnings": val.get("warnings", []),
        }

    # 1. Symbolic Laurent check for each enclosed pole
    pole_checks = []
    res_sum = sp.Integer(0)
    for entry in val.get("enclosed_poles", []):
        pt = parser.parse(entry["point"])
        claimed_res = parser.parse(entry["residue"])
        res_sum += claimed_res
        pole_checks.append(verify_residue_laurent(expr, var, pt, claimed_res, residual_fn))

    orient_sign = sp.Integer(1) if val.get("orientation", "ccw") == "ccw" else sp.Integer(-1)
    sum_check = residual_fn(claimed, orient_sign * 2 * sp.pi * sp.I * res_sum)
    all_sym_ok = sum_check["status"] == "symbolically_checked" and all(
        c["status"] == "symbolically_checked" for c in pole_checks
    )

    # 2. Independent mpmath numerical contour integration if concrete (no extra free symbols)
    numeric_check = None
    contour = val.get("contour")
    if expr.free_symbols <= {var} and contour in {"unit_circle", "disk"}:
        try:
            c_val = complex(parser.parse(val["center"]).evalf(30))
            r_val = float(parser.parse(val["radius"]).evalf(30))
            if r_val > 0:
                mpmath.mp.dps = 30
                f_num = sp.lambdify(var, expr, modules=["mpmath"])
                sign_num = 1 if val.get("orientation", "ccw") == "ccw" else -1

                def integrand(t):
                    z_t = mpmath.mpc(c_val.real, c_val.imag) + r_val * mpmath.exp(mpmath.j * t)
                    dz_dt = mpmath.j * r_val * mpmath.exp(mpmath.j * t)
                    return sign_num * f_num(z_t) * dz_dt

                num_val = mpmath.quad(integrand, [0, 2 * mpmath.pi])
                sym_val = mpmath.mpc(complex(claimed.evalf(30)))
                err = abs(num_val - sym_val)
                scale = max(mpmath.mpf(1), abs(sym_val))
                ok_num = bool(err < mpmath.mpf("1e-10") * scale)
                numeric_check = {
                    "numerical_value": str(mpmath.nstr(num_val, 15)),
                    "symbolic_value": str(mpmath.nstr(sym_val, 15)),
                    "relative_error": str(mpmath.nstr(err / scale, 6)),
                    "passed": ok_num,
                }
                if not ok_num:
                    return {
                        "status": "counterexample",
                        "method": "mpmath complex contour numerical integration mismatch",
                        "numeric_check": numeric_check,
                        "pole_checks": pole_checks,
                    }
        except Exception:  # noqa: BLE001
            numeric_check = None

    if all_sym_ok:
        method = (
            "Laurent residue cross-check + mpmath contour quadrature"
            if numeric_check and numeric_check["passed"]
            else "Laurent residue cross-check + residue theorem sum"
        )
        return {
            "status": "symbolically_checked",
            "method": method,
            "pole_checks": pole_checks,
            "numeric_check": numeric_check,
            "scope": "Verifies enclosed pole residues and sum; branch cuts and big-arc decay require checking warnings.",
        }
    return {
        "status": "unresolved",
        "reason": "Could not verify all enclosed pole residues symbolically",
        "pole_checks": pole_checks,
        "numeric_check": numeric_check,
    }


def find_interval_singularities(
    expr: sp.Basic, var: sp.Symbol, lo: sp.Basic, hi: sp.Basic, assumptions, parser, context
) -> tuple[list[str], list[str]]:
    """Detect real singularities strictly inside (lo, hi) for definite integral FTC safety."""
    points, symbolic_sets = _candidate_singularities(expr, var, sp.S.Reals)
    interior = []
    uncertain = list(symbolic_sets)
    for pt in points:
        info = classify_singularity(expr, var, pt)
        if info["kind"] == "removable":
            continue
        # Compare lo < pt < hi (assuming lo <= hi; also handle reversed bounds hi < pt < lo)
        lo_cmp = _eval_sign(pt - lo, assumptions, parser, context)
        hi_cmp = _eval_sign(hi - pt, assumptions, parser, context)
        if (lo_cmp == 1 and hi_cmp == 1) or (lo_cmp == -1 and hi_cmp == -1):
            interior.append(f"{pt} ({info['kind']})")
        elif lo_cmp is None or hi_cmp is None:
            uncertain.append(f"{pt} (position relative to [{lo}, {hi}] undecided)")
    return interior, uncertain
