"""Arbitrary-rank symbolic tensor algebra (sympy.tensor.array) and analytical mechanics (Lagrange/Hamilton)."""

from __future__ import annotations

import re

import sympy as sp
from sympy.tensor.array import ImmutableDenseNDimArray, permutedims, tensorcontraction, tensorproduct

from math_agent.parsing import MAX_MATRIX_ENTRIES, MathInputError


def _to_ndim_array(value) -> ImmutableDenseNDimArray:
    if isinstance(value, ImmutableDenseNDimArray):
        arr = value
    elif isinstance(value, sp.MatrixBase):
        arr = ImmutableDenseNDimArray(value.tolist())
    elif isinstance(value, (list, tuple)):
        arr = ImmutableDenseNDimArray(value)
    else:
        raise MathInputError("Expected a nested list or Matrix representing a tensor")
    size = 1
    for dim in arr.shape:
        size *= dim
    if size > MAX_MATRIX_ENTRIES:
        raise MathInputError(f"Tensor exceeds {MAX_MATRIX_ENTRIES} entries")
    return arr


def _from_ndim_array(arr):
    if not isinstance(arr, ImmutableDenseNDimArray):
        return sp.simplify(arr)
    rank = arr.rank()
    if rank == 0:
        return sp.simplify(arr[()])
    if rank == 1:
        return sp.Matrix([sp.simplify(x) for x in arr])
    if rank == 2:
        return sp.Matrix(arr.tolist()).applyfunc(sp.simplify)
    return arr.applyfunc(sp.simplify)


def _einsum(spec: str, tensors: list[ImmutableDenseNDimArray]):
    """Symbolic Einstein summation over arbitrary-rank SymPy N-dim arrays (e.g. 'ij,jk->ik', 'ijk,jk->i', 'ii->')."""
    cleaned = spec.replace(" ", "")
    if "->" in cleaned:
        lhs, rhs = cleaned.split("->", 1)
    else:
        lhs, rhs = cleaned, None
    in_subs = lhs.split(",")
    if len(in_subs) != len(tensors):
        raise MathInputError(f"einsum expects {len(in_subs)} tensor(s) for '{spec}', got {len(tensors)}")
    for sub, arr in zip(in_subs, tensors):
        if not re.fullmatch(r"[A-Za-z]*", sub):
            raise MathInputError(f"Invalid einsum index label '{sub}'; use ASCII letters")
        if len(sub) != arr.rank():
            raise MathInputError(
                f"Tensor rank {arr.rank()} does not match einsum subscript '{sub}' (length {len(sub)})"
            )

    # Build combined axis label list and verify matching dimensions for repeated labels
    combined_labels: list[str] = []
    label_dims: dict[str, int] = {}
    for sub, arr in zip(in_subs, tensors):
        for ch, dim in zip(sub, arr.shape):
            if ch in label_dims and label_dims[ch] != dim:
                raise MathInputError(
                    f"Dimension mismatch on contracted index '{ch}': {label_dims[ch]} vs {dim}"
                )
            label_dims[ch] = dim
            combined_labels.append(ch)

    if rhs is None:
        # Standard NumPy convention: keep indices appearing exactly once, sorted alphabetically
        rhs = "".join(sorted(ch for ch in set(combined_labels) if combined_labels.count(ch) == 1))
    else:
        if not re.fullmatch(r"[A-Za-z]*", rhs):
            raise MathInputError(f"Invalid einsum output subscript '{rhs}'")
        if len(set(rhs)) != len(rhs):
            raise MathInputError("Duplicate indices in einsum output are not supported")
        unknown = set(rhs) - set(combined_labels)
        if unknown:
            raise MathInputError(f"Output index(es) {sorted(unknown)} not present in inputs")

    # Compute tensor product of all inputs
    prod = tensors[0] if len(tensors) == 1 else tensorproduct(*tensors)
    cur_labels = list(combined_labels)

    # Contract any index appearing >= 2 times that is NOT in rhs (or repeated copies of an index in rhs)
    # Handle indices appearing > 2 times cleanly by contracting pairwise if summed out
    for ch in list(dict.fromkeys(cur_labels)):
        positions = [idx for idx, lab in enumerate(cur_labels) if lab == ch]
        if len(positions) >= 2 and ch not in rhs:
            prod = tensorcontraction(prod, tuple(positions))
            cur_labels = [lab for lab in cur_labels if lab != ch]
        elif len(positions) >= 2 and ch in rhs:
            raise MathInputError(
                f"Repeated index '{ch}' also appearing in output '{rhs}' (diagonal extraction) is not supported"
            )

    # Sum over any remaining single index not present in rhs (rare, e.g. 'ij->i' summing over j)
    for ch in list(cur_labels):
        if ch not in rhs:
            axis = cur_labels.index(ch)
            # Contract with ones vector of length label_dims[ch]
            ones = ImmutableDenseNDimArray([sp.Integer(1)] * label_dims[ch])
            prod = tensorcontraction(tensorproduct(prod, ones), (axis, len(cur_labels)))
            cur_labels.pop(axis)

    if rhs and cur_labels != list(rhs):
        perm = [cur_labels.index(ch) for ch in rhs]
        prod = permutedims(prod, perm)

    return _from_ndim_array(prod)


def compute_tensor_contract(expr, params: dict, parser) -> dict:
    """Execute arbitrary-rank tensor contraction, outer product, permutation, or Einstein summation."""
    einsum_spec = params.get("einsum")
    if einsum_spec is not None:
        if not isinstance(einsum_spec, str) or not einsum_spec.strip():
            raise MathInputError("einsum must be a non-empty string, e.g. 'ij,jk->ik'")
        n_inputs = len(einsum_spec.split("->", 1)[0].split(","))
        if n_inputs == 1:
            tensors = [_to_ndim_array(expr)]
        else:
            if not isinstance(expr, (list, tuple)) or len(expr) != n_inputs:
                raise MathInputError(f"Expected a list of {n_inputs} tensors for einsum '{einsum_spec}'")
            tensors = [_to_ndim_array(item) for item in expr]
        res = _einsum(einsum_spec, tensors)
        return {
            "result": res,
            "shape": list(res.shape) if hasattr(res, "shape") else [],
            "rank": len(res.shape) if hasattr(res, "shape") else 0,
        }

    if params.get("outer"):
        if not isinstance(expr, (list, tuple)) or len(expr) < 2:
            raise MathInputError("outer=true requires a list of at least 2 tensors")
        tensors = [_to_ndim_array(item) for item in expr]
        res = _from_ndim_array(tensorproduct(*tensors))
        return {
            "result": res,
            "shape": list(res.shape) if hasattr(res, "shape") else [],
            "rank": len(res.shape) if hasattr(res, "shape") else 0,
        }

    arr = _to_ndim_array(expr)
    if "axes" in params:
        axes = params["axes"]
        if not isinstance(axes, list) or not axes:
            raise MathInputError("axes must be a non-empty list of axis index pairs, e.g. [[0, 1]]")
        tuples = []
        for pair in axes:
            if not isinstance(pair, list) or len(pair) < 2 or not all(type(i) is int for i in pair):
                raise MathInputError("Each entry in axes must be a list of at least 2 integer axis indices")
            tuples.append(tuple(pair))
        arr = tensorcontraction(arr, *tuples)
    if "permutation" in params:
        perm = params["permutation"]
        if not isinstance(perm, list) or not all(type(i) is int for i in perm):
            raise MathInputError("permutation must be a list of integer axis indices")
        arr = permutedims(arr, perm)

    res = _from_ndim_array(arr)
    return {
        "result": res,
        "shape": list(res.shape) if hasattr(res, "shape") else [],
        "rank": len(res.shape) if hasattr(res, "shape") else 0,
    }


def _coord_func(item, t_sym: sp.Symbol, parser) -> sp.Basic:
    parsed = parser.parse(item) if isinstance(item, str) else item
    if isinstance(parsed, sp.Symbol):
        fn = sp.Function(str(parsed))
        return fn(t_sym)
    return parsed


def compute_lagrange_equations(lagrangian: sp.Basic, params: dict, parser) -> dict:
    """Derive Euler-Lagrange equations d/dt(dL/dqdot_i) - dL/dq_i = Q_i, generalized momenta, and energy function."""
    t_sym = parser.symbol(params.get("variable", "t"))
    raw_coords = params.get("coordinates")
    if not isinstance(raw_coords, list) or not raw_coords or len(raw_coords) > 20:
        raise MathInputError("lagrange_equations requires coordinates as a non-empty list (max 20)")
    coords = [_coord_func(c, t_sym, parser) for c in raw_coords]
    raw_forces = params.get("forces")
    if raw_forces is None:
        forces = [sp.Integer(0)] * len(coords)
    else:
        if not isinstance(raw_forces, list) or len(raw_forces) != len(coords):
            raise MathInputError("forces must be a list matching coordinates length")
        forces = [parser.parse(str(f)) for f in raw_forces]

    # Substitute q_i(t) and qdot_i(t) with temporary dummies for clean partial differentiation
    q_dummies = [sp.Dummy(f"q_{i}") for i in range(len(coords))]
    qd_dummies = [sp.Dummy(f"qd_{i}") for i in range(len(coords))]
    qdots = [sp.diff(q, t_sym) for q in coords]

    # Replace derivatives first, then coordinates
    to_dummy = list(zip(qdots, qd_dummies)) + list(zip(coords, q_dummies))
    from_dummy = list(zip(qd_dummies, qdots)) + list(zip(q_dummies, coords))
    l_dummy = lagrangian.subs(to_dummy)

    equations = []
    momenta = []
    energy = -lagrangian
    for q, qdot, qd, qdd, force in zip(coords, qdots, q_dummies, qd_dummies, forces):
        p_i = sp.simplify(sp.diff(l_dummy, qdd).subs(from_dummy))
        dL_dq = sp.simplify(sp.diff(l_dummy, qd).subs(from_dummy))
        lhs = sp.simplify(sp.diff(p_i, t_sym) - dL_dq)
        equations.append(sp.Eq(lhs, force, evaluate=False))
        momenta.append(p_i)
        energy = energy + p_i * qdot

    return {
        "equations": equations,
        "generalized_momenta": [str(p) for p in momenta],
        "generalized_momenta_latex": [sp.latex(p) for p in momenta],
        "energy_function": str(sp.simplify(energy)),
        "energy_function_latex": sp.latex(sp.simplify(energy)),
    }


def compute_hamilton_equations(hamiltonian: sp.Basic, params: dict, parser) -> dict:
    """Derive canonical Hamilton equations qdot_i = dH/dp_i, pdot_i = -dH/dq_i (and optional Poisson bracket)."""
    t_sym = parser.symbol(params.get("variable", "t"))
    raw_coords = params.get("coordinates")
    raw_momenta = params.get("momenta")
    if not isinstance(raw_coords, list) or not isinstance(raw_momenta, list):
        raise MathInputError("hamilton_equations requires coordinates and momenta as lists")
    if not raw_coords or len(raw_coords) != len(raw_momenta) or len(raw_coords) > 20:
        raise MathInputError("coordinates and momenta must be non-empty lists of identical length (max 20)")

    coords = [parser.parse(str(c)) for c in raw_coords]
    momenta = [parser.parse(str(p)) for p in raw_momenta]

    q_dummies = [sp.Dummy(f"hq_{i}") for i in range(len(coords))]
    p_dummies = [sp.Dummy(f"hp_{i}") for i in range(len(momenta))]
    to_dummy = list(zip(coords, q_dummies)) + list(zip(momenta, p_dummies))
    from_dummy = list(zip(q_dummies, coords)) + list(zip(p_dummies, momenta))
    h_dummy = hamiltonian.subs(to_dummy)

    equations = []
    for q, p, qd, pd in zip(coords, momenta, q_dummies, p_dummies):
        dH_dp = sp.simplify(sp.diff(h_dummy, pd).subs(from_dummy))
        neg_dH_dq = sp.simplify(-sp.diff(h_dummy, qd).subs(from_dummy))
        q_lhs = sp.Derivative(q, t_sym) if q.has(t_sym) else sp.Symbol(f"{q}_dot")
        p_lhs = sp.Derivative(p, t_sym) if p.has(t_sym) else sp.Symbol(f"{p}_dot")
        equations.append(sp.Eq(q_lhs, dH_dp, evaluate=False))
        equations.append(sp.Eq(p_lhs, neg_dH_dq, evaluate=False))

    poisson = None
    if "observable" in params and params["observable"] is not None:
        obs = parser.parse(str(params["observable"]))
        obs_dummy = obs.subs(to_dummy)
        pb = sp.Integer(0)
        for qd, pd in zip(q_dummies, p_dummies):
            pb += sp.diff(obs_dummy, qd) * sp.diff(h_dummy, pd) - sp.diff(obs_dummy, pd) * sp.diff(
                h_dummy, qd
            )
        poisson = sp.simplify(pb.subs(from_dummy))

    return {
        "equations": equations,
        "poisson_bracket": None if poisson is None else str(poisson),
        "poisson_bracket_latex": None if poisson is None else sp.latex(poisson),
    }
