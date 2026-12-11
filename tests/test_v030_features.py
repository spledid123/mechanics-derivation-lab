"""Tests for v0.3.0 features: input_latex fix, complex analysis, mpmath numerics, Z3 SMT, tensors & mechanics."""

import tempfile
import unittest
from pathlib import Path

from math_agent.engine import _expr_latex
from math_agent.executor import Executor
from math_agent.models import (
    ContextRequest,
    ExportRequest,
    MathRequest,
    ReadRequest,
    RecordRequest,
    VerifyRequest,
)
from math_agent.parsing import Parser
from math_agent.service import Service


class V030FeatureTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "test.sqlite3"
        self.executor = Executor(max_workers=1, timeout=20)
        self.service = Service(self.db, self.executor)

    async def asyncTearDown(self):
        await self.executor.close()
        self._tmp.cleanup()

    def _ctx(self, symbols=None, constraints=None, problem="v0.3.0 test"):
        res = self.service.context(
            ContextRequest(
                action="create",
                problem=problem,
                symbols=symbols or {},
                constraints=constraints or [],
            )
        )
        return res["derivation_id"]

    async def _math(self, did, op, expr=None, params=None, expr_id=None):
        return await self.service.math(
            MathRequest(
                derivation_id=did,
                operation=op,
                expression=expr,
                expression_id=expr_id,
                parameters=params or {},
            )
        )

    async def _verify(self, did, step_id, reference=None):
        return await self.service.verify(
            VerifyRequest(derivation_id=did, step_id=step_id, reference=reference)
        )

    async def test_input_latex_unevaluated_mul_bugfix(self):
        p = Parser()
        tex_exp = _expr_latex(p.parse("exp(-I * k * 2 * pi / Lx * x)"))
        self.assertNotIn(r"\pi - i", tex_exp)
        self.assertIn("- \\frac{2 i", tex_exp)

        tex_frac = _expr_latex(p.parse("(x**2 - 1)/(x - 1)"))
        self.assertEqual(tex_frac, r"\frac{x^{2} - 1}{x - 1}")

        tex_unit = _expr_latex(p.parse("1 / (Lx**2 * Ly**2) * Lx**2 * Ly**2"))
        self.assertNotIn(r"\cdot 1", tex_unit)

    async def test_singularities_classification_and_regions(self):
        did = self._ctx(
            symbols={
                "z": {"properties": {"complex": True}},
                "a": {"properties": {"real": True, "positive": True}},
            }
        )
        # Double pole at 0 and simple pole at 2
        s1 = await self._math(
            did, "singularities", "1/(z**2*(z - 2))", {"variable": "z", "region": "complex"}
        )
        self.assertTrue(s1["ok"])
        by_pt = {item["point"]: item for item in s1["output"]["value"]["singularities"]}
        self.assertEqual(by_pt["0"]["kind"], "pole")
        self.assertEqual(by_pt["0"]["order"], 2)
        self.assertEqual(by_pt["2"]["kind"], "pole")
        self.assertEqual(by_pt["2"]["order"], 1)

        # Removable singularity sin(z)/z at 0
        s2 = await self._math(did, "singularities", "sin(z)/z", {"variable": "z", "region": "complex"})
        self.assertEqual(s2["output"]["value"]["singularities"][0]["kind"], "removable")

        # Essential singularity exp(1/z) at 0
        s3 = await self._math(did, "singularities", "exp(1/z)", {"variable": "z", "region": "complex"})
        self.assertIn("essential", s3["output"]["value"]["singularities"][0]["kind"])

        # Parametric poles filtered to upper half plane (a > 0 => only I*a inside)
        s4 = await self._math(
            did, "singularities", "1/(z**2 + a**2)", {"variable": "z", "region": "upper_half_plane"}
        )
        self.assertEqual(s4["output"]["expressions"], ["I*a"])

    async def test_residue_and_auto_laurent_verification(self):
        did = self._ctx(
            symbols={
                "z": {"properties": {"complex": True}},
                "a": {"properties": {"real": True, "positive": True}},
                "k": {"properties": {"real": True, "positive": True}},
            }
        )
        # Higher-order pole: Res(exp(z)/(z - 1)**3, z=1) = E/2
        s1 = await self._math(did, "residue", "exp(z)/(z - 1)**3", {"variable": "z", "point": "1"})
        self.assertEqual(s1["output"]["expressions"][0], "E/2")
        v1 = await self._verify(did, s1["step_id"])
        self.assertEqual(v1["status"], "symbolically_checked")

        # Parametric pole: Res(exp(I*k*z)/(z**2 + a**2), z=I*a) = exp(-a*k)/(2*I*a)
        s2 = await self._math(did, "residue", "exp(I*k*z)/(z**2 + a**2)", {"variable": "z", "point": "I*a"})
        v2 = await self._verify(did, s2["step_id"])
        self.assertEqual(v2["status"], "symbolically_checked")
        v2_ref = await self._verify(did, s2["step_id"], reference="exp(-a*k)/(2*I*a)")
        self.assertEqual(v2_ref["status"], "symbolically_checked")

    async def test_contour_integral_symbolic_and_mpmath_cross_check(self):
        did = self._ctx(
            symbols={
                "z": {"properties": {"complex": True}},
                "a": {"properties": {"real": True, "positive": True}},
            }
        )
        # Upper half plane: oint 1/(z^2 + a^2) dz = pi / a
        s1 = await self._math(
            did, "contour_integral", "1/(z**2 + a**2)", {"variable": "z", "contour": "upper_half_plane"}
        )
        v1 = await self._verify(did, s1["step_id"])
        self.assertEqual(v1["status"], "symbolically_checked")
        v1_ref = await self._verify(did, s1["step_id"], reference="pi/a")
        self.assertEqual(v1_ref["status"], "symbolically_checked")

        # Concrete unit circle: (z + 1)/(z^2*(z - 2)) has only z=0 (order 2) inside -> -3*pi*I/2
        s2 = await self._math(
            did, "contour_integral", "(z + 1)/(z**2*(z - 2))", {"variable": "z", "contour": "unit_circle"}
        )
        v2 = await self._verify(did, s2["step_id"])
        self.assertEqual(v2["status"], "symbolically_checked")
        self.assertTrue(v2["numeric_check"]["passed"])
        v2_ref = await self._verify(did, s2["step_id"], reference="-3*pi*I/2")
        self.assertEqual(v2_ref["status"], "symbolically_checked")

        # Pole on boundary => warning and unresolved verification
        s3 = await self._math(
            did, "contour_integral", "1/(z - 1)", {"variable": "z", "contour": "unit_circle"}
        )
        self.assertTrue(s3["output"]["value"]["boundary_poles"])
        v3 = await self._verify(did, s3["step_id"])
        self.assertEqual(v3["status"], "unresolved")

    async def test_definite_integral_interior_singularity_guard(self):
        did = self._ctx(symbols={"x": {"properties": {"real": True}}})
        # 1/(x - 1/2)**2 on [0, 1] has an interior pole at x = 1/2; verify must NOT pass FTC
        s_bad = await self._math(
            did, "integrate", "1/(x - 1/2)**2", {"variable": "x", "lower": "0", "upper": "1"}
        )
        v_bad = await self._verify(did, s_bad["step_id"])
        self.assertEqual(v_bad["status"], "unresolved")
        self.assertTrue(v_bad.get("interior_singularities"))

        # Clean integral still verifies
        s_ok = await self._math(did, "integrate", "x**2", {"variable": "x", "lower": "0", "upper": "1"})
        v_ok = await self._verify(did, s_ok["step_id"])
        self.assertEqual(v_ok["status"], "symbolically_checked")

    async def test_nsolve_transcendental_and_degree8_poly(self):
        did = self._ctx(symbols={"x": {"properties": {"real": True}}, "y": {"properties": {"real": True}}})
        # Transcendental Stefan equation: x*exp(x**2)*erf(x) = 1/sqrt(pi)
        s1 = await self._math(
            did,
            "nsolve",
            "Eq(x*exp(x**2)*erf(x), 1/sqrt(pi))",
            {"variable": "x", "initial": "0.6", "precision": 20},
        )
        self.assertTrue(s1["ok"])
        v1 = await self._verify(did, s1["step_id"])
        self.assertEqual(v1["status"], "numerically_checked")

        # Degree-8 PRF dispersion relation directly via all_poly_roots + real_only
        s2 = await self._math(
            did,
            "nsolve",
            "Eq(-0.018 + 2e-5*x**2 - 1e-16*x**8, 0)",
            {"variable": "x", "all_poly_roots": True, "real_only": True, "precision": 15},
        )
        self.assertTrue(s2["ok"])
        pos_roots = sorted(float(sol["x"]) for sol in s2["output"]["solutions"] if float(sol["x"]) > 0)
        self.assertEqual(len(pos_roots), 2)
        self.assertAlmostEqual(pos_roots[0], 30.055437, places=4)
        self.assertAlmostEqual(pos_roots[1], 74.233168, places=4)
        v2 = await self._verify(did, s2["step_id"])
        self.assertEqual(v2["status"], "numerically_checked")

        # Multivariate system
        s3 = await self._math(
            did,
            "nsolve",
            "[Eq(x**2 + y**2, 1), Eq(x - y, 0)]",
            {"variables": ["x", "y"], "initial": ["0.7", "0.7"], "precision": 15},
        )
        v3 = await self._verify(did, s3["step_id"])
        self.assertEqual(v3["status"], "numerically_checked")

    async def test_nintegrate_real_and_complex_contour(self):
        did = self._ctx(symbols={"x": {"properties": {"real": True}}, "z": {"properties": {"complex": True}}})
        # Real improper Gaussian integral
        s1 = await self._math(
            did, "nintegrate", "exp(-x**2)", {"variable": "x", "lower": "0", "upper": "oo", "precision": 15}
        )
        self.assertAlmostEqual(float(s1["output"]["expressions"][0]), 0.886226925452758, places=10)

        # Complex circle contour: oint_{|z|=1} exp(z)/z dz = 2*pi*I
        s2 = await self._math(
            did,
            "nintegrate",
            "exp(z)/z",
            {"variable": "z", "contour": "circle", "center": "0", "radius": "1", "precision": 15},
        )
        self.assertTrue(s2["ok"])
        val = complex(Parser().parse(s2["output"]["expressions"][0]).evalf(15))
        self.assertAlmostEqual(val.real, 0.0, places=10)
        self.assertAlmostEqual(val.imag, 6.283185307179586, places=10)

    async def test_smt_check_and_z3_ask_fallback(self):
        did = self._ctx(
            symbols={
                "a": {"properties": {"real": True}},
                "b": {"properties": {"real": True}},
                "c": {"properties": {"real": True}},
                "d": {"properties": {"real": True}},
                "x": {"properties": {"real": True}},
            }
        )
        # Cauchy-Schwarz inequality proved by Z3 NLSAT
        s1 = await self._math(
            did, "smt_check", "(a*c + b*d)**2 <= (a**2 + b**2)*(c**2 + d**2)", {"mode": "prove"}
        )
        self.assertEqual(s1["output"]["value"]["status"], "proved")
        v1 = await self._verify(did, s1["step_id"])
        self.assertEqual(v1["status"], "smt_proved")

        # Strict AM-GM fails when a == b => counterexample
        s2 = await self._math(did, "smt_check", "a**2 + b**2 > 2*a*b", {"mode": "prove"})
        self.assertEqual(s2["output"]["value"]["status"], "counterexample")
        v2 = await self._verify(did, s2["step_id"])
        self.assertEqual(v2["status"], "counterexample")

        # ask() falls back to Z3 for nonlinear positive polynomial x^2 - x + 1
        s3 = await self._math(did, "ask", "x**2 - x + 1", {"predicate": "positive"})
        self.assertIs(s3["output"]["value"], True)
        self.assertEqual(s3["output"]["engine"], "z3")

    async def test_tensor_contract_lagrange_and_hamilton(self):
        did = self._ctx(
            symbols={
                "t": {"properties": {"real": True}},
                "m": {"properties": {"real": True, "positive": True}},
                "l": {"properties": {"real": True, "positive": True}},
                "g": {"properties": {"real": True, "positive": True}},
                "k": {"properties": {"real": True, "positive": True}},
                "c": {"properties": {"real": True, "positive": True}},
                "q": {"kind": "function"},
                "p": {"kind": "function"},
                "theta": {"kind": "function"},
            }
        )
        # Rank-3 tensor contracted with rank-2 tensor: ijk,jk->i
        s_t = await self._math(
            did,
            "tensor_contract",
            "[[[[1, 0], [0, 2]], [[0, 3], [4, 0]]], [[1, 2], [3, 4]]]",
            {"einsum": "ijk,jk->i"},
        )
        v_t = await self._verify(did, s_t["step_id"], reference="Matrix([[9], [18]])")
        self.assertEqual(v_t["status"], "symbolically_checked")

        # Lagrange equations for damped pendulum
        s_lag = await self._math(
            did,
            "lagrange_equations",
            "m*l**2*diff(theta(t), t)**2/2 + m*g*l*cos(theta(t))",
            {"coordinates": ["theta(t)"], "forces": ["-c*diff(theta(t), t)"], "variable": "t"},
        )
        v_lag = await self._verify(
            did,
            s_lag["step_id"],
            reference="Eq(m*l**2*diff(theta(t), t, 2) + m*g*l*sin(theta(t)), -c*diff(theta(t), t))",
        )
        self.assertEqual(v_lag["status"], "symbolically_checked")

        # Hamilton equations for harmonic oscillator + Poisson bracket {H, H} = 0
        s_ham = await self._math(
            did,
            "hamilton_equations",
            "p(t)**2/(2*m) + k*q(t)**2/2",
            {
                "coordinates": ["q(t)"],
                "momenta": ["p(t)"],
                "variable": "t",
                "observable": "p(t)**2/(2*m) + k*q(t)**2/2",
            },
        )
        self.assertEqual(s_ham["output"]["value"]["poisson_bracket"], "0")
        self.assertEqual(len(s_ham["output"]["expressions"]), 2)

        # Native Chinese Markdown export renders cleanly
        exp = self.service.export(ExportRequest(derivation_id=did))
        self.assertTrue(exp["ok"])
        self.assertIn("高阶张量缩并", exp["content"])
        self.assertIn("拉格朗日动力学方程", exp["content"])
        self.assertIn("哈密顿正则方程", exp["content"])

    async def test_llm_guardrails_and_single_variable_solve(self):
        did = self._ctx(symbols={"x": {"properties": {"real": True}}})
        # record_step(inference) emits an explicit guardrail warning
        rec = self.service.record(
            RecordRequest(
                derivation_id=did,
                kind="inference",
                description="Manual algebra step",
                expression="Eq(x, 2)",
            )
        )
        self.assertIn("warning", rec)
        self.assertIn("symbolic_math", rec["warning"])

        # export on unverified-only branch reports warnings and zero calculation_count
        exp = self.service.export(ExportRequest(derivation_id=did, include_content=False))
        self.assertEqual(exp["calculation_count"], 0)
        self.assertEqual(exp["verified_count"], 0)
        self.assertTrue(exp.get("warnings"))

        # solve accepts singular variable="x" cleanly
        s_sol = await self._math(did, "solve", "Eq(x**2 - 4, 0)", {"variable": "x"})
        self.assertTrue(s_sol["ok"])
        self.assertEqual(len(s_sol["output"]["solutions"]), 2)

        # Unexpected parameter error reports allowed parameter list
        s_bad = await self._math(did, "solve", "Eq(x - 1, 0)", {"unknown_key": "x"})
        self.assertFalse(s_bad["ok"])
        self.assertIn("Allowed parameters for solve", s_bad["execution"]["message"])

        # Uncomputed record_step verified with reference MUST NOT be upgraded from unverified
        v_rec = await self.service.verify(
            VerifyRequest(
                derivation_id=did,
                branch_id="main",
                step_id=rec["step_id"],
                reference="Eq(x, 2)",
            )
        )
        self.assertEqual(v_rec["status"], "symbolically_checked")
        persisted = self.service.read(
            ReadRequest(derivation_id=did, branch_id="main", step_id=rec["step_id"])
        )
        self.assertEqual(persisted["steps"][0]["status"], "unverified")
        exp_main = self.service.export(ExportRequest(derivation_id=did, branch_id="main"))
        self.assertEqual(exp_main["verified_count"], 0)
        self.assertIn("**记录类型**：推理步骤（状态：`未核验（unverified）`）", exp_main["content"])
        self.assertIn("**参考比对记录（未计算步骤）**", exp_main["content"])

        # Fork branch verifying an inherited calculation step isolates branch-local effective_status
        self.service.context(
            ContextRequest(
                action="fork",
                derivation_id=did,
                branch_id="alt",
                parent_branch_id="main",
            )
        )
        v_calc = await self.service.verify(
            VerifyRequest(
                derivation_id=did,
                branch_id="alt",
                step_id=s_sol["step_id"],
            )
        )
        self.assertEqual(v_calc["status"], "solution_residuals_checked")
        exp_alt_json = self.service.export(ExportRequest(derivation_id=did, branch_id="alt", format="json"))
        exp_main_json = self.service.export(ExportRequest(derivation_id=did, branch_id="main", format="json"))
        self.assertEqual(exp_alt_json["verified_count"], 1)
        self.assertEqual(exp_main_json["verified_count"], 0)

    async def test_review_p1_p2_soundness_and_precision_regressions(self):
        # P1 #1: Definite integral with undecided parametric pole MUST NOT pass FTC verification
        did_int = self._ctx(
            symbols={"x": {"properties": {"real": True}}, "a": {"properties": {"real": True}}}
        )
        s_param = await self._math(
            did_int, "integrate", "1/(x - a)**2", {"variable": "x", "lower": "0", "upper": "1"}
        )
        v_param = await self._verify(did_int, s_param["step_id"])
        self.assertEqual(v_param["status"], "unresolved")
        self.assertTrue(v_param.get("uncertain_singularities"))

        # Once a > 2 excludes the interval, FTC verification passes cleanly
        did_int_safe = self._ctx(
            symbols={"x": {"properties": {"real": True}}, "a": {"properties": {"real": True}}},
            constraints=["a > 2"],
        )
        s_safe = await self._math(
            did_int_safe, "integrate", "1/(x - a)**2", {"variable": "x", "lower": "0", "upper": "1"}
        )
        v_safe = await self._verify(did_int_safe, s_safe["step_id"])
        self.assertEqual(v_safe["status"], "symbolically_checked")

        # P1 #2: SMT dropping unsupported premise MUST NOT emit spurious counterexample or sat
        did_smt = self._ctx(
            symbols={"x": {"properties": {"real": True}}},
            constraints=["exp(x) > 100"],
        )
        s_ce = await self._math(did_smt, "smt_check", "x > 0", {"mode": "prove"})
        self.assertEqual(s_ce["output"]["value"]["status"], "unresolved")
        self.assertIn("exp(x) > 100", s_ce["output"]["value"].get("dropped_premises", []))
        s_sat = await self._math(did_smt, "smt_check", "x < 0", {"mode": "sat"})
        self.assertEqual(s_sat["output"]["value"]["status"], "unresolved")
        # Sound proof without needing the dropped premise still succeeds
        s_ok_proof = await self._math(did_smt, "smt_check", "x**2 >= 0", {"mode": "prove"})
        self.assertEqual(s_ok_proof["output"]["value"]["status"], "proved")

        # P1 #3: SMT rejects explicitly non-real (real=False) and non-finite symbols
        did_cplx = self._ctx(
            symbols={
                "z": {"properties": {"real": False}},
                "w": {"properties": {"infinite": True}},
            }
        )
        s_nonreal = await self._math(did_cplx, "smt_check", "z**2 >= 0", {"mode": "prove"})
        self.assertEqual(s_nonreal["output"]["value"]["status"], "unresolved")
        s_inf = await self._math(did_cplx, "smt_check", "w >= w", {"mode": "prove"})
        self.assertEqual(s_inf["output"]["value"]["status"], "unresolved")

        # P2 #4: High-precision decimal literal preserves >17 digits through Parser.parse and nsolve verify
        raw_35 = "1.2345678901234567890123456789012345"
        parsed_35 = Parser().parse(raw_35)
        self.assertEqual(str(parsed_35.evalf(35)), raw_35)
        did_num = self._ctx(symbols={"x": {"properties": {"real": True}}})
        s_hp = await self._math(
            did_num, "nsolve", "Eq(x**2, 2)", {"variable": "x", "initial": "1.4", "precision": 35}
        )
        v_hp = await self._verify(did_num, s_hp["step_id"])
        self.assertEqual(v_hp["status"], "numerically_checked")

        # P2 #5: TOCTOU revision check in verify() rejects stale result if context updates mid-flight
        did_race = self._ctx(symbols={"x": {"properties": {"real": True}}})
        s_race = await self._math(did_race, "simplify", "(x + 1)**2 - (x**2 + 2*x + 1)")
        orig_run = self.executor.run

        async def racing_run(payload):
            out = await orig_run(payload)
            self.service.context(
                ContextRequest(
                    action="update",
                    derivation_id=did_race,
                    expected_revision=0,
                    constraints=["x > 0"],
                )
            )
            return out

        self.executor.run = racing_run
        try:
            v_race = await self._verify(did_race, s_race["step_id"])
        finally:
            self.executor.run = orig_run
        self.assertEqual(v_race["status"], "stale_context")
        checks_after = self.service.read(ReadRequest(derivation_id=did_race))["checks"]
        step_checks = [c for c in checks_after if c.get("step_id") == s_race["step_id"]]
        self.assertEqual(step_checks, [])

        # P2 #6: substitute transforms inherited domain_requirements cleanly
        did_sub = self._ctx(
            symbols={"x": {"properties": {"real": True}}, "y": {"properties": {"real": True}}}
        )
        s_frac = await self._math(did_sub, "simplify", "1/(x - 1)")
        self.assertIn("Ne(x - 1, 0)", s_frac["output"]["domain_requirements"])

        s_shift = await self._math(
            did_sub,
            "substitute",
            expr_id=s_frac["output"]["expression_ids"][0],
            params={"substitutions": {"x": "y + 1"}},
        )
        self.assertIn("Ne(y, 0)", s_shift["output"]["domain_requirements"])
        self.assertNotIn("Ne(x - 1, 0)", s_shift["output"]["domain_requirements"])

        s_viol = await self._math(
            did_sub,
            "substitute",
            expr_id=s_frac["output"]["expression_ids"][0],
            params={"substitutions": {"x": "1"}},
        )
        self.assertIn("False", s_viol["output"]["domain_requirements"])

        s_ok_sub = await self._math(
            did_sub,
            "substitute",
            expr_id=s_frac["output"]["expression_ids"][0],
            params={"substitutions": {"x": "2"}},
        )
        self.assertEqual(s_ok_sub["output"]["domain_requirements"], [])

        # P2 #8: Both lockfiles include z3-solver for clean CI
        root = Path(__file__).resolve().parents[1]
        self.assertIn("z3-solver==", (root / "requirements.lock").read_text(encoding="utf-8"))
        self.assertIn("z3-solver==", (root / "requirements-dev.lock").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
