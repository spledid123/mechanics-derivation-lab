"""Check the mathematics of reference answers, not the quality of an LLM.

Conditions and physical interpretation in cases.json still require review of
each model's answer. No time stepping or spatial simulation is performed here.
"""

import sympy as s
from sympy.core.facts import InconsistentAssumptions

CASE_IDS = {f"M{i:02}" for i in range(1, 25)}


def equal(left, right):
    if isinstance(left, s.MatrixBase):
        assert left.shape == right.shape
        for value in left - right:
            equal(value, 0)
    else:
        residual = s.simplify(s.expand(left - right))
        assert residual == 0, f"nonzero residual: {residual}"


def verify_reference(case_id):
    if case_id not in CASE_IDS:
        raise KeyError(case_id)
    x, t = s.symbols("x t", real=True)
    if case_id == "M01":
        dimensions = s.Matrix([[1, 1, 1, 0, 0], [1, -3, -1, 1, 1], [-2, 0, -1, -1, 0]])
        equal(dimensions * s.Matrix([1, -1, 0, -2, -2]), s.zeros(3, 1))
        equal(dimensions * s.Matrix([0, 1, -1, 1, 1]), s.zeros(3, 1))
        assert len(dimensions.nullspace()) == 2
    elif case_id == "M02":
        drho, g, d, mu, U = s.symbols("drho g d mu U", positive=True)
        root = s.solve(s.Eq(drho * s.pi * d**3 * g / 6, 3 * s.pi * mu * d * U), U)[0]
        equal(root, drho * g * d**2 / (18 * mu))
    elif case_id == "M03":
        y, h, mu, px = s.symbols("y h mu px", nonzero=True)
        velocity = px * y * (y - h) / (2 * mu)
        equal(mu * s.diff(velocity, y, 2), px)
        equal(velocity.subs(y, 0), 0)
        equal(velocity.subs(y, h), 0)
        equal(s.integrate(velocity, (y, 0, h)), -px * h**3 / (12 * mu))
    elif case_id == "M04":
        rho, R, gamma = s.symbols("rho R gamma", positive=True)
        tc = s.sqrt(rho * R**3 / gamma)
        equal(rho * R / tc**2, gamma / R**2)
    elif case_id == "M05":
        m, c, h, A, T0, Ta = s.symbols("m c h A T0 Ta", nonzero=True)
        temperature = Ta + (T0 - Ta) * s.exp(-h * A * t / (m * c))
        equal(m * c * s.diff(temperature, t) + h * A * (temperature - Ta), 0)
        equal(temperature.subs(t, 0), T0)
    elif case_id == "M06":
        L, qs, q0 = s.symbols("L qs q0", nonzero=True)
        q = qs + (q0 - qs) * s.exp(-x / L)
        equal(L * s.diff(q, x), qs - q)
        equal(q.subs(x, 0), q0)
    elif case_id == "M07":
        z, w = s.symbols("z w", positive=True)
        for root in (w * (-z + s.sqrt(z**2 - 1)), w * (-z - s.sqrt(z**2 - 1))):
            equal(root**2 + 2 * z * w * root + w**2, 0)
        for mode in (s.exp(-w * t), t * s.exp(-w * t)):
            equal(s.diff(mode, t, 2) + 2 * w * s.diff(mode, t) + w**2 * mode, 0)
    elif case_id == "M08":
        kappa, tau = s.symbols("kappa tau", positive=True)
        ell = s.sqrt(kappa * tau)
        equal(1 / tau, kappa / ell**2)
    elif case_id == "M09":
        L, U, kappa = s.symbols("L U kappa", positive=True)
        Pe = U * L / kappa
        equal((kappa / L**2) / (U / L), 1 / Pe)
        equal((U / L) / (U / L), 1)
    elif case_id == "M10":
        a, b, k = s.symbols("a b k", positive=True)
        sigma = a * k**2 - b * k**4
        star = s.sqrt(a / (2 * b))
        equal(s.diff(sigma, k).subs(k, star), 0)
        equal(s.diff(sigma, k, 2).subs(k, star), -4 * a)
        equal(sigma.subs(k, star), a**2 / (4 * b))
        equal(2 * s.pi / star, 2 * s.pi * s.sqrt(2 * b / a))
    elif case_id == "M11":
        a, b, c, d, lam = s.symbols("a b c d lam", real=True)
        J = s.Matrix([[a, b], [c, d]])
        polynomial = J.charpoly()
        equal(polynomial.as_expr().subs(polynomial.gen, lam), lam**2 - (a + d) * lam + (a * d - b * c))
        assert all(value.is_negative for value in s.diag(-1, -2).eigenvals())
        assert s.diag(-1, 1).det() < 0
        assert s.Matrix([[0, -1], [1, 0]]).trace() == 0
    elif case_id == "M12":
        L, EI = s.symbols("L EI", positive=True)
        n = s.Symbol("n", integer=True, positive=True)
        mode = s.sin(n * s.pi * x / L)
        P = EI * (n * s.pi / L) ** 2
        equal(EI * s.diff(mode, x, 4) + P * s.diff(mode, x, 2), 0)
        for position in (0, L):
            equal(mode.subs(x, position), 0)
            equal(s.diff(mode, x, 2).subs(x, position), 0)
        equal(P.subs(n, 1), s.pi**2 * EI / L**2)
    elif case_id == "M13":
        a, b, c, d, mu, lam = s.symbols("a b c d mu lam", real=True)
        F = s.Matrix([[a, b], [c, d]])
        J = F.det()
        W = mu * (s.trace(F.T * F) - 2) / 2 - mu * s.log(J) + lam * s.log(J) ** 2 / 2
        computed = s.Matrix(2, 2, lambda i, j: s.diff(W, F[i, j]))
        expected = mu * (F - F.inv().T) + lam * s.log(J) * F.inv().T
        equal(computed, expected)
    elif case_id == "M14":
        e11, e22, e, mu = s.symbols("e11 e22 e mu", real=True)
        E = s.Matrix([[e11, e], [e, e22]])
        W = mu * s.trace(E * E)
        equal(s.diff(W, e) / 2, 2 * mu * e)
        assert s.diff(W, e) != 2 * mu * e
    elif case_id == "M15":
        h = s.Symbol("h", nonzero=True)
        u = s.Function("u")(x)
        plus = sum(s.diff(u, x, n) * h**n / s.factorial(n) for n in range(7))
        stencil = s.expand((plus + plus.subs(h, -h) - 2 * u) / h**2)
        equal(stencil, s.diff(u, x, 2) + h**2 * s.diff(u, x, 4) / 12 + h**4 * s.diff(u, x, 6) / 360)
    elif case_id == "M16":
        theta = s.Symbol("theta", real=True)
        r = s.Symbol("r", real=True)
        G = 1 + r * (s.exp(s.I * theta) - 2 + s.exp(-s.I * theta))
        equal(s.expand_complex(G), 1 - 4 * r * s.sin(theta / 2) ** 2)
        allowed = s.reduce_inequalities([1 - 4 * r >= -1, 1 - 4 * r <= 1, r >= 0], r).as_set()
        assert allowed == s.Interval(0, s.Rational(1, 2))
    elif case_id == "M17":
        C, theta = s.symbols("C theta", real=True)
        G = 1 - s.I * C * s.sin(theta)
        equal(s.expand(G * s.conjugate(G)), 1 + C**2 * s.sin(theta) ** 2)
        assert (G * s.conjugate(G)).subs({C: s.Rational(1, 10), theta: s.pi / 2}) > 1
    elif case_id == "M18":
        U, dt, dx, kappa = s.symbols("U dt dx kappa", positive=True)
        C, r = U * dt / dx, kappa * dt / dx**2
        equal((1 - C - 2 * r) + (C + r) + r, 1)
        bound = 1 / (U / dx + 2 * kappa / dx**2)
        equal(bound.subs(U, 0), dx**2 / (2 * kappa))
        equal(bound.subs(kappa, 0), dx / U)
        # Separate limits are insufficient: both pass, but the joint one fails.
        assert s.Rational(4, 5) <= 1 and s.Rational(2, 5) <= s.Rational(1, 2)
        assert s.Rational(4, 5) + 2 * s.Rational(2, 5) > 1
    elif case_id == "M19":
        r, z = s.symbols("r z", nonnegative=True)
        G = 1 / (1 + 4 * r * z)
        equal((1 + 4 * r * z) * G, 1)
        assert s.factor(1 - G).is_nonnegative and G.is_positive
    elif case_id == "M20":
        r, z = s.symbols("r z", nonnegative=True)
        G = (1 - 2 * r * z) / (1 + 2 * r * z)
        equal(1 - G**2, 8 * r * z / (1 + 2 * r * z) ** 2)
        assert G.subs({r: 1, z: 1}) < 0
        assert abs(G.subs({r: 1, z: 1})) < 1
    elif case_id == "M21":
        a, b = s.symbols("a b", nonzero=True)
        lhs, rhs = (x + 1) ** 2 / a, (x * x + 2 * x + 1) / b
        assert lhs.subs({x: 1, a: 1, b: 2}) != rhs.subs({x: 1, a: 1, b: 2})
        equal((lhs - rhs) * a * b, b * (x + 1) ** 2 - a * (x * x + 2 * x + 1))
    elif case_id == "M22":
        equal(s.sqrt(x * x), s.Abs(x))
        positive = s.Symbol("p", positive=True)
        equal(s.sqrt(positive**2), positive)
        assert s.sqrt(x * x).subs(x, -1) != x.subs(x, -1)
    elif case_id == "M23":
        D, S, C1, C2 = s.symbols("D S C1 C2", nonzero=True)
        T = -S * x * x / (2 * D) + C1 * x + C2
        equal(D * s.diff(T, x, 2) + S, 0)
        assert s.diff(T, C1) != 0 and s.diff(T, C2) != 0
    elif case_id == "M24":
        try:
            s.Symbol("k", positive=True, negative=True)
        except InconsistentAssumptions:
            return
        raise AssertionError("Contradictory assumptions were accepted")
