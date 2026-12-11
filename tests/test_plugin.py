"""Mathematical, state and worker regressions for the MCP plugin."""

import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["PYTHONPATH"] = str(ROOT / "src")

from math_agent.engine import calculate, compare, validate_context, verify
from math_agent.executor import Executor
from math_agent.models import (
    CompareRequest,
    ContextRequest,
    ExportRequest,
    MathRequest,
    ReadRequest,
    RecordRequest,
    VerifyRequest,
)
from math_agent.parsing import MathInputError, Parser
from math_agent.service import Service


def context(**symbols):
    return {
        "symbols": {
            name: {"properties": properties, "kind": "symbol", "unit": None}
            for name, properties in symbols.items()
        },
        "assumptions": [],
        "boundary_conditions": [],
    }


def calc(operation, expression, ctx=None, **parameters):
    return calculate(
        {"operation": operation, "expression": expression, "parameters": parameters}, ctx or context()
    )


class MathEngineTests(unittest.TestCase):
    def test_parser_rejects_executable_syntax(self):
        for source in ["__import__('os')", "x.__class__", "[x for x in y]", "open('file')", "(lambda: 1)()"]:
            with self.subTest(source=source), self.assertRaises(MathInputError):
                Parser().parse(source)

    def test_division_domain_is_not_erased(self):
        output = calc("simplify", "x/x")
        self.assertEqual(output["expressions"], ["1"])
        self.assertIn("Ne(x, 0)", output["domain_requirements"])

    def test_square_root_uses_recorded_assumptions(self):
        self.assertEqual(calc("simplify", "sqrt(x**2)", context(x={"real": True}))["value"], "Abs(x)")
        self.assertEqual(calc("simplify", "sqrt(x**2)", context(x={"positive": True}))["value"], "x")

    def test_solve_preserves_three_stationary_points(self):
        output = calc(
            "solve",
            "2*a*k-4*b*k**3",
            context(a={"positive": True}, b={"positive": True}, k={"real": True}),
            variables=["k"],
        )
        self.assertEqual(len(output["solutions"]), 3)

    def test_partial_derivative_and_series(self):
        self.assertEqual(calc("diff", "a*k**2-b*k**4", variable="k")["value"], "2*a*k - 4*b*k**3")
        self.assertIn("O(x**4)", calc("series", "exp(x)", variable="x", order=4)["value"])

    def test_finite_difference_weights(self):
        result = calc("finite_diff_weights", None, order=2, points=["-h", "0", "h"], point="0")
        self.assertEqual(len(result["value"]), 3)
        self.assertEqual(result["value"][1], "-2/h**2")

    def test_matrix_jacobian(self):
        self.assertEqual(
            calc("jacobian", "[x+y,x*y]", variables=["x", "y"])["expressions"], ["Matrix([[1, 1], [y, x]])"]
        )

    def test_euler_lagrange(self):
        ctx = context(t={}, m={"positive": True}, k={"positive": True})
        ctx["symbols"]["q"] = {"kind": "function", "properties": {}, "unit": "m"}
        output = calc(
            "euler_equations", "m*diff(q(t),t)**2/2-k*q(t)**2/2", ctx, functions=["q(t)"], variables=["t"]
        )
        self.assertIn("Derivative(q(t), (t, 2))", output["expressions"][0])

    def test_joint_step_inequalities(self):
        output = calc(
            "reduce_inequalities",
            "[r >= 0, 1-4*r >= -1, 1-4*r <= 1]",
            context(r={"real": True}),
            variables=["r"],
        )
        self.assertIn("1/2", output["value"])

    def test_output_denominators_and_equation_projection(self):
        output = calc("solve", "a*x-b", variables=["x"])
        self.assertIn("Ne(a, 0)", output["domain_requirements"])
        projected = calculate(
            {
                "operation": "diff",
                "expression": "Eq(q,x**2)",
                "expression_part": "rhs",
                "parameters": {"variable": "x"},
            },
            context(),
        )
        self.assertEqual(projected["value"], "2*x")

    def test_dimensions_and_missing_units(self):
        ctx = context(L={}, T={})
        ctx["symbols"]["L"]["unit"] = "m"
        ctx["symbols"]["T"]["unit"] = "s"
        self.assertIs(calc("dimensions", "L+T", ctx)["value"]["consistent"], False)
        self.assertIsNone(calc("dimensions", "L+unknown", ctx)["value"]["consistent"])
        self.assertIs(calc("dimensions", "exp(L)", ctx)["value"]["consistent"], False)
        self.assertIs(calc("dimensions", "L/(100*L)", ctx)["value"]["consistent"], True)

    def test_dimensionless_groups(self):
        ctx = context(F={}, rho={}, mu={}, U={}, d={})
        for name, unit in {"F": "N", "rho": "kg/m^3", "mu": "Pa*s", "U": "m/s", "d": "m"}.items():
            ctx["symbols"][name]["unit"] = unit
        self.assertEqual(
            calc("pi_groups", None, ctx, variables=["F", "rho", "mu", "U", "d"])["value"][
                "independent_groups"
            ],
            2,
        )

    def test_conflicting_assumptions_rejected(self):
        with self.assertRaises(ValueError):
            validate_context(context(k={"positive": True, "negative": True}))

    def test_different_denominators_are_not_certified(self):
        ctx = context(x={"real": True}, a={"nonzero": True}, b={"nonzero": True})
        left = {"expression": "(x+1)**2/a"}
        right = {"expression": "(x**2+2*x+1)/b"}
        self.assertEqual(compare(left, right, ctx)["status"], "counterexample")

    def test_integral_check_and_unsupported_check(self):
        request = {"operation": "integrate", "expression": "x**2", "parameters": {"variable": "x"}}
        output = calculate(request, context())
        step = {"operation": "integrate", "context": context(), "request": request, "output": output}
        self.assertEqual(verify(step)["status"], "symbolically_checked")
        step["operation"] = "series"
        self.assertEqual(verify(step)["status"], "unresolved")

    def test_ode_back_substitution_and_initial_condition(self):
        ctx = context(t={"real": True}, k={"positive": True})
        ctx["symbols"]["y"] = {"kind": "function", "properties": {}, "unit": None}
        request = {
            "operation": "dsolve",
            "expression": "Eq(diff(y(t),t),-k*y(t))",
            "parameters": {"ics": {"y(0)": "2"}},
        }
        output = calculate(request, ctx)
        self.assertEqual(
            verify({"operation": "dsolve", "context": ctx, "request": request, "output": output})["status"],
            "ode_residual_checked",
        )

    def test_counterexamples_respect_nonpositive_properties(self):
        ctx = context(x={"nonpositive": True})
        report = compare({"expression": "x"}, {"expression": "Abs(x)"}, ctx)
        self.assertEqual(report["status"], "counterexample")
        self.assertLessEqual(int(report["witness"]["x"]), 0)

    def test_equation_residual_scaling_is_unresolved(self):
        self.assertEqual(
            compare({"expression": "Eq(x,0)"}, {"expression": "Eq(2*x,0)"}, context())["status"], "unresolved"
        )

    def test_matrix_reference_can_have_counterexample(self):
        self.assertEqual(
            compare({"expression": "Matrix([[x,0]])"}, {"expression": "Matrix([[0,0]])"}, context())[
                "status"
            ],
            "counterexample",
        )


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.service = Service(Path(self.directory.name) / "state.db", Executor(timeout=20))
        self.addAsyncCleanup(self.service.executor.close)
        created = self.service.context(
            ContextRequest(action="create", problem="derive", symbols={"x": {"properties": {"real": True}}})
        )
        self.derivation = created["derivation_id"]

    def fork(self, name):
        return self.service.context(
            ContextRequest(action="fork", derivation_id=self.derivation, branch_id=name)
        )

    async def test_workers_and_concurrent_branch_isolation(self):
        self.fork("left")
        self.fork("right")

        async def run(branch, expression):
            return await self.service.math(
                MathRequest(
                    derivation_id=self.derivation, branch_id=branch, operation="expand", expression=expression
                )
            )

        left, right = await asyncio.gather(run("left", "(x+1)**2"), run("right", "(x-1)**2"))
        self.assertTrue(left["ok"], left)
        self.assertTrue(right["ok"], right)
        self.assertNotEqual(left["output"]["value"], right["output"]["value"])
        with self.assertRaises(ValueError):
            self.service.read(
                ReadRequest(derivation_id=self.derivation, branch_id="left", step_id=right["step_id"])
            )

    async def test_fork_snapshot_and_persistence(self):
        step = self.service.record(
            RecordRequest(derivation_id=self.derivation, kind="note", description="shared given")
        )
        self.fork("child")
        late = self.service.record(
            RecordRequest(derivation_id=self.derivation, kind="note", description="later given")
        )
        restored = Service(Path(self.directory.name) / "state.db")
        child = restored.read(ReadRequest(derivation_id=self.derivation, branch_id="child"))
        self.assertEqual([s["id"] for s in child["steps"]], [step["step_id"]])
        with self.assertRaises(ValueError):
            restored.read(
                ReadRequest(derivation_id=self.derivation, branch_id="child", step_id=late["step_id"])
            )

    async def test_context_revision_marks_old_results_stale(self):
        step = self.service.record(
            RecordRequest(
                derivation_id=self.derivation, kind="inference", description="claim", expression="x"
            )
        )
        self.service.context(
            ContextRequest(
                action="update",
                derivation_id=self.derivation,
                expected_revision=0,
                symbols={"x": {"properties": {"positive": True}}},
            )
        )
        result = await self.service.verify(
            VerifyRequest(derivation_id=self.derivation, step_id=step["step_id"], reference="x")
        )
        self.assertEqual(result["status"], "stale_context")
        with self.assertRaises(ValueError):
            self.service.context(
                ContextRequest(
                    action="update", derivation_id=self.derivation, expected_revision=0, assumptions=[]
                )
            )

    async def test_expression_reuse_retains_domains_and_rejects_negative_index(self):
        first = await self.service.math(
            MathRequest(derivation_id=self.derivation, operation="simplify", expression="x/x")
        )
        expression_id = first["output"]["expression_ids"][0]
        second = await self.service.math(
            MathRequest(derivation_id=self.derivation, operation="expand", expression_id=expression_id)
        )
        self.assertIn("Ne(x, 0)", second["output"]["domain_requirements"])
        with self.assertRaises(ValueError):
            await self.service.math(
                MathRequest(
                    derivation_id=self.derivation, operation="expand", expression_id=first["step_id"] + ":-1"
                )
            )

    async def test_comparison_refuses_different_conditions(self):
        self.fork("alternative")
        left = self.service.record(
            RecordRequest(derivation_id=self.derivation, kind="inference", description="left", expression="x")
        )
        self.service.context(
            ContextRequest(
                action="update",
                derivation_id=self.derivation,
                branch_id="alternative",
                expected_revision=0,
                assumptions=["different boundary condition"],
            )
        )
        right = self.service.record(
            RecordRequest(
                derivation_id=self.derivation,
                branch_id="alternative",
                kind="inference",
                description="right",
                expression="x",
            )
        )
        result = await self.service.compare(
            CompareRequest(
                derivation_id=self.derivation,
                left_branch="main",
                right_branch="alternative",
                left_step_id=left["step_id"],
                right_step_id=right["step_id"],
            )
        )
        self.assertEqual(result["status"], "conditions_differ")

    async def test_timeout_releases_worker_capacity(self):
        short = Executor(max_workers=1, timeout=0.001)
        self.addAsyncCleanup(short.close)
        result = await short.run(
            {
                "action": "calculate",
                "request": {"operation": "simplify", "expression": "x"},
                "context": context(),
            }
        )
        self.assertEqual(result["code"], "timeout")
        self.assertFalse(short.active)
        result = await self.service.executor.run(
            {
                "action": "calculate",
                "request": {"operation": "expand", "expression": "(x+1)**2"},
                "context": context(),
            }
        )
        self.assertTrue(result["ok"], result)

    async def test_cancel_kills_worker(self):
        task = asyncio.create_task(
            self.service.executor.run(
                {
                    "action": "calculate",
                    "request": {"operation": "integrate", "expression": "x", "parameters": {"variable": "x"}},
                    "context": context(),
                }
            )
        )
        while not self.service.executor.active:
            await asyncio.sleep(0.001)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(self.service.executor.active)

    async def test_persisted_expression_ids_and_worker_reuse(self):
        first = await self.service.math(
            MathRequest(derivation_id=self.derivation, operation="expand", expression="(x+1)**2")
        )
        second = await self.service.math(
            MathRequest(
                derivation_id=self.derivation,
                operation="diff",
                expression_id=first["output"]["expression_ids"][0],
                parameters={"variable": "x"},
            )
        )
        self.assertEqual(second["output"]["value"], "2*x + 2")
        # Worker is reused from idle pool instead of respawning
        self.assertEqual(len(self.service.executor._idle), 1)
        read_back = self.service.read(ReadRequest(derivation_id=self.derivation, step_id=first["step_id"]))
        self.assertEqual(read_back["steps"][0]["output"]["expression_ids"], [f"{first['step_id']}:0"])

    async def test_compare_ignore_text_and_solution_set(self):
        self.fork("alt")
        self.service.context(
            ContextRequest(
                action="update",
                derivation_id=self.derivation,
                branch_id="alt",
                expected_revision=0,
                assumptions=["extra verbal remark only"],
            )
        )
        left = self.service.record(
            RecordRequest(
                derivation_id=self.derivation, kind="inference", description="eq1", expression="Eq(x, 0)"
            )
        )
        right = self.service.record(
            RecordRequest(
                derivation_id=self.derivation,
                branch_id="alt",
                kind="inference",
                description="eq2",
                expression="Eq(2*x, 0)",
            )
        )
        strict = await self.service.compare(
            CompareRequest(
                derivation_id=self.derivation,
                left_branch="main",
                right_branch="alt",
                left_step_id=left["step_id"],
                right_step_id=right["step_id"],
            )
        )
        self.assertEqual(strict["status"], "conditions_differ")
        flexible = await self.service.compare(
            CompareRequest(
                derivation_id=self.derivation,
                left_branch="main",
                right_branch="alt",
                left_step_id=left["step_id"],
                right_step_id=right["step_id"],
                ignore_text_assumptions=True,
                check_solution_set=True,
            )
        )
        self.assertEqual(flexible["status"], "symbolically_checked")

    async def test_native_export_all_formats_and_runnable_python(self):
        step = await self.service.math(
            MathRequest(
                derivation_id=self.derivation,
                operation="integrate",
                expression="3*x**2",
                parameters={"variable": "x"},
            )
        )
        await self.service.verify(VerifyRequest(derivation_id=self.derivation, step_id=step["step_id"]))
        note = self.service.record(
            RecordRequest(
                derivation_id=self.derivation,
                kind="modeling",
                description="Cubic antiderivative check",
                depends_on=[step["step_id"]],
            )
        )

        # Markdown written to relative path under data_dir/exports (default format)
        md = self.service.export(ExportRequest(derivation_id=self.derivation, output_path="report.md"))
        self.assertEqual(md["format"], "markdown")
        self.assertTrue(Path(md["written_path"]).is_file())
        self.assertIn("符号与单位", md["content"])
        self.assertIn("推导步骤", md["content"])
        self.assertIn("3 x^{2}", md["content"])
        self.assertIn("符号残差为零（symbolically_checked）", md["content"])
        self.assertIn("**依赖步骤**：第 1 步", md["content"])
        self.assertIn("Cubic antiderivative check", md["content"])
        self.assertEqual(md["step_count"], 2)

        # LaTeX standalone and fragment
        tex = self.service.export(
            ExportRequest(derivation_id=self.derivation, format="latex", standalone=True)
        )
        self.assertIn(r"\usepackage{ctex}", tex["content"])
        self.assertIn(r"\subsection*{符号与单位}", tex["content"])
        self.assertIn(r"\end{document}", tex["content"])
        frag = self.service.export(
            ExportRequest(
                derivation_id=self.derivation,
                format="latex",
                standalone=False,
                step_ids=[step["step_id"]],
            )
        )
        self.assertNotIn(r"\documentclass", frag["content"])
        self.assertEqual(frag["step_count"], 1)

        # JSON archive
        js = self.service.export(
            ExportRequest(derivation_id=self.derivation, format="json", include_content=True)
        )
        import json as _json

        parsed = _json.loads(js["content"])
        self.assertEqual(parsed["summary"]["step_count"], 2)
        self.assertEqual(parsed["steps"][1]["id"], note["step_id"])

        # Standalone runnable Python export
        py_path = Path(self.directory.name) / "exported_formula.py"
        py_exp = self.service.export(
            ExportRequest(
                derivation_id=self.derivation,
                format="python",
                output_path=str(py_path),
            )
        )
        self.assertTrue(py_path.is_file())
        namespace: dict = {}
        exec(compile(py_exp["content"], str(py_path), "exec"), namespace)  # noqa: S102
        expr_id = step["output"]["expression_ids"][0]
        self.assertAlmostEqual(namespace["evaluate"](expr_id, {"x": 2.0}), 8.0)


class ExpandedCapabilitiesTests(unittest.TestCase):
    def test_matrix_algebra_and_continuum_helpers(self):
        ctx = context(e11={"real": True}, e22={"real": True}, e={"real": True}, mu={"positive": True})
        w = calc(
            "simplify",
            "mu*double_contraction(Matrix([[e11, e], [e, e22]]), Matrix([[e11, e], [e, e22]]))",
            ctx,
        )
        self.assertEqual(w["value"], "mu*(2*e**2 + e11**2 + e22**2)")
        sym_check = calc("simplify", "sym_part(Matrix([[1, 2], [4, 5]]))")
        self.assertEqual(sym_check["expressions"], ["Matrix([[1, 3], [3, 5]])"])
        dev = calc("simplify", "trace(dev_part(Matrix([[a, b, c], [d, e, f], [g, h, k]])))")
        self.assertEqual(dev["value"], "0")
        inv_2d = calc("simplify", "invariants(Matrix([[a, b], [c, d]]))")
        self.assertEqual(len(inv_2d["expressions"]), 2)
        indexed = calc("simplify", "Matrix([[a, b], [c, d]]).T[0, 1]")
        self.assertEqual(indexed["value"], "c")

    def test_hyperelastic_matrix_diff(self):
        ctx = context(
            a={"real": True}, b={"real": True}, c={"real": True}, d={"real": True}, mu={"positive": True}
        )
        expr = "mu*(trace(Matrix([[a, b], [c, d]]).T * Matrix([[a, b], [c, d]])) - 2)/2 - mu*log(det(Matrix([[a, b], [c, d]])))"
        result = calc("matrix_diff", expr, ctx, variables="Matrix([[a, b], [c, d]])")
        step = {
            "operation": "matrix_diff",
            "context": ctx,
            "request": {
                "operation": "matrix_diff",
                "expression": expr,
                "parameters": {"variables": "Matrix([[a, b], [c, d]])"},
            },
            "output": result,
        }
        expected = "mu*(Matrix([[a, b], [c, d]]) - inv(Matrix([[a, b], [c, d]])).T)"
        self.assertEqual(verify(step, reference=expected)["status"], "symbolically_checked")

    def test_curvilinear_vector_calculus(self):
        ctx = context(r={"positive": True}, theta={"real": True}, phi={"real": True}, z={"real": True})
        # Cylindrical: div(grad(r**2 + z**2)) == laplacian(r**2 + z**2) == 6
        lap_cyl = calc(
            "laplacian", "r**2 + z**2", ctx, variables=["r", "theta", "z"], coordinate_system="cylindrical"
        )
        self.assertEqual(calc("simplify", lap_cyl["expressions"][0], ctx)["value"], "6")
        # Spherical: laplacian(1/r) == 0 for r > 0
        lap_sph = calc(
            "laplacian", "1/r", ctx, variables=["r", "theta", "phi"], coordinate_system="spherical"
        )
        self.assertEqual(calc("simplify", lap_sph["expressions"][0], ctx)["value"], "0")
        # Cylindrical curl of gradient is zero
        grad = calc(
            "gradient",
            "r**2*cos(theta) + z",
            ctx,
            variables=["r", "theta", "z"],
            coordinate_system="cylindrical",
        )
        curl = calc(
            "curl",
            grad["expressions"][0],
            ctx,
            variables=["r", "theta", "z"],
            coordinate_system="cylindrical",
        )
        self.assertEqual(
            calc("simplify", curl["expressions"][0], ctx)["expressions"], ["Matrix([[0], [0], [0]])"]
        )

    def test_ode_derivative_bc_and_pde_verification(self):
        ctx = context(y={"real": True}, h={"positive": True}, mu={"positive": True}, p_x={"real": True})
        ctx["symbols"]["v"] = {"kind": "function", "properties": {}, "unit": None}
        req = {
            "operation": "dsolve",
            "expression": "Eq(mu*diff(v(y), y, 2), p_x)",
            "parameters": {"ics": {"v(0)": "0", "diff(v(y), y).subs(y, h)": "0"}},
        }
        out = calculate(req, ctx)
        checked = verify({"operation": "dsolve", "context": ctx, "request": req, "output": out})
        self.assertEqual(checked["status"], "ode_residual_checked")

        pde_ctx = context(x={"real": True}, t={"real": True}, c={"positive": True})
        pde_ctx["symbols"]["u"] = {"kind": "function", "properties": {}, "unit": None}
        pde_req = {
            "operation": "pdsolve",
            "expression": "Eq(diff(u(x, t), t) + c*diff(u(x, t), x), 0)",
            "parameters": {},
        }
        pde_out = calculate(pde_req, pde_ctx)
        pde_check = verify(
            {"operation": "pdsolve", "context": pde_ctx, "request": pde_req, "output": pde_out}
        )
        self.assertEqual(pde_check["status"], "pde_residual_checked")

    def test_transforms_solvers_linalg_and_auto_checks(self):
        ctx = context(t={"positive": True}, s={"positive": True}, a={"positive": True}, x={"real": True})
        lap = calc("laplace_transform", "exp(-a*t)", ctx, variable="t", transform_variable="s", noconds=True)
        self.assertEqual(lap["value"], "1/(a + s)")
        inv_lap = calc("inverse_laplace_transform", "1/(s + a)", ctx, variable="s", transform_variable="t")
        self.assertIn("exp(-a*t)", inv_lap["value"])

        # Inverse, eigenvalues, eigenvects, nullspace, finite_diff_weights auto-verification
        for op, expr, params in [
            ("inverse", "Matrix([[a, 1], [0, a]])", {}),
            ("eigenvalues", "Matrix([[2, 1], [0, 3]])", {}),
            ("eigenvects", "Matrix([[2, 1], [0, 3]])", {}),
            ("nullspace", "Matrix([[1, 2], [2, 4]])", {}),
            ("finite_diff_weights", None, {"order": 2, "points": ["-h", "0", "h"], "point": "0"}),
            ("trigsimp", "sin(x)**2 + cos(x)**2", {}),
            ("solveset", "x**2 - 4", {"variable": "x", "domain": "real"}),
            ("integrate", "x**2", {"variable": "x", "lower": "0", "upper": "a"}),
        ]:
            req = {"operation": op, "expression": expr, "parameters": params}
            out = calculate(req, ctx)
            ver = verify({"operation": op, "context": ctx, "request": req, "output": out})
            self.assertIn(ver["status"], {"symbolically_checked", "solution_residuals_checked"}, (op, ver))

    def test_constraints_refine_ask_and_units(self):
        ctx = context(a={"real": True}, b={"real": True})
        ctx["constraints"] = ["a > b"]
        validate_context(ctx)
        refined = calc("refine", "Abs(a - b)", ctx)
        self.assertEqual(refined["value"], "a - b")
        asked = calc("ask", "a - b", ctx, predicate="positive")
        self.assertIs(asked["value"], True)

        # Matrix dimensions check & unit conversion
        uctx = context(L={"positive": True}, T={"positive": True})
        uctx["symbols"]["L"]["unit"] = "m"
        uctx["symbols"]["T"]["unit"] = "s"
        mat_dim = calc("dimensions", "Matrix([[L, L/T], [T, L/T**2]])", uctx)
        self.assertIs(mat_dim["value"]["consistent"], True)
        converted = calc("convert_units", "100", uctx, from_unit="cm", to_unit="m")
        self.assertEqual(converted["expressions"], ["1"])
        sym_conv = calc("convert_units", "L", uctx, from_unit="km", to_unit="m")
        self.assertEqual(sym_conv["expressions"], ["1000*L"])


if __name__ == "__main__":
    unittest.main()
