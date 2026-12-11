"""Application API shared by MCP, tests and deterministic trajectory replays."""

from math_agent.engine import validate_context
from math_agent.executor import Executor
from math_agent.exporter import render_export, resolve_output_path
from math_agent.models import API_VERSION
from math_agent.storage import Store, math_signature, signature


class Service:
    def __init__(self, path, executor=None):
        self.store = Store(path)
        self.executor = executor or Executor()

    def context(self, request):
        if request.action == "create":
            if not request.problem:
                raise ValueError("create requires a problem")
            if request.branch_id != "main":
                raise ValueError("create always uses branch_id main")
            context = {
                "symbols": {name: spec.model_dump() for name, spec in (request.symbols or {}).items()},
                "constraints": request.constraints or [],
                "assumptions": request.assumptions or [],
                "boundary_conditions": request.boundary_conditions or [],
            }
            validate_context(context)
            result = self.store.create(request.problem, context)
        else:
            if not request.derivation_id:
                raise ValueError("derivation_id is required")
            if request.problem is not None:
                raise ValueError("problem is set only when creating a derivation")
            if request.action == "fork":
                parent = self.store.branch(request.derivation_id, request.parent_branch_id)
                result = self.store.fork(parent, request.branch_id)
            else:
                result = self.store.branch(request.derivation_id, request.branch_id)
                if request.action == "update":
                    context = {**result["context"]}
                    if request.symbols is not None:
                        context["symbols"] = {
                            **context["symbols"],
                            **{name: spec.model_dump() for name, spec in request.symbols.items()},
                        }
                    for field in ("constraints", "assumptions", "boundary_conditions"):
                        value = getattr(request, field)
                        if value is not None:
                            context[field] = value
                    validate_context(context)
                    before = result["context"]
                    result = self.store.update(result, context, request.expected_revision)
                    self.store.record_check(
                        result,
                        {
                            "kind": "context_revision",
                            "before": before,
                            "after": context,
                            "revision": result["revision"],
                        },
                    )
        return {"ok": True, "api_version": API_VERSION, **result}

    def _branch(self, request):
        return self.store.branch(request.derivation_id, request.branch_id)

    async def math(self, request):
        branch = self._branch(request)
        data = request.model_dump()
        if request.expression_id:
            if request.expression:
                raise ValueError("Use expression or expression_id, not both")
            step_id, separator, index = request.expression_id.partition(":")
            source = self.store.step(branch, step_id)
            if source["stale"]:
                raise ValueError("Referenced expression is stale after a context change")
            values = source.get("output", {}).get("expressions", [])
            if not values and source.get("expression"):
                values = [source["expression"]]
            if not separator and len(values) != 1:
                raise ValueError("Use an explicit expression_id index for multiple results")
            position = int(index) if separator else 0
            if not 0 <= position < len(values):
                raise ValueError("Expression index is outside the returned results")
            data["expression"] = values[position]
            data["inherited_domains"] = source.get("output", {}).get("domain_requirements", [])
        outcome = await self.executor.run(
            {"action": "calculate", "request": data, "context": branch["context"]}
        )
        payload = {
            "kind": "calculation",
            "operation": request.operation,
            "request": data,
            "output": outcome.get("data", {}),
            "execution": {key: value for key, value in outcome.items() if key != "data"},
        }
        step = self.store.append(branch, payload)
        return {
            "ok": outcome["ok"],
            "step_id": step["id"],
            "stale": step["stale"],
            "status": "computed" if outcome["ok"] else "calculation_failed",
            "context_revision": branch["revision"],
            "output": step["output"],
            "execution": step["execution"],
        }

    def record(self, request):
        branch = self._branch(request)
        for step_id in request.depends_on:
            step = self.store.step(branch, step_id)
            if step["stale"]:
                raise ValueError("A dependency is stale after a context change")
        step = self.store.append(
            branch,
            {
                "kind": request.kind,
                "description": request.description,
                "expression": request.expression,
                "depends_on": request.depends_on,
                "status": "unverified",
            },
        )
        payload = {
            "ok": True,
            "step_id": step["id"],
            "status": "unverified",
            "stale": step["stale"],
        }
        if request.kind == "inference" or request.expression:
            payload["warning"] = (
                "record_step stores UNVERIFIED prose only and performs NO symbolic computation. "
                "For algebraic manipulation, calculus, solving, or formula verification, call "
                "symbolic_math followed by verify_step instead."
            )
        return payload

    async def verify(self, request):
        branch = self._branch(request)
        step = self.store.step(branch, request.step_id)
        if step["stale"]:
            return {"ok": True, "status": "stale_context", "reason": "Recompute under the current context"}
        result = await self.executor.run({"action": "verify", "step": step, "reference": request.reference})
        current_branch = self._branch(request)
        current_step = self.store.step(current_branch, request.step_id)
        if current_branch["revision"] != branch["revision"] or current_step["stale"]:
            return {
                "ok": True,
                "status": "stale_context",
                "reason": "Branch context changed during verification; recompute under the current context",
            }
        check = self.store.record_check(
            current_branch,
            {
                "step_id": request.step_id,
                "reference": request.reference,
                **result.get("data", {}),
                "execution": {k: v for k, v in result.items() if k != "data"},
            },
        )
        if step.get("kind") == "calculation" and check.get("status") not in {None, "unresolved"}:
            self.store.set_step_status(current_branch, request.step_id, check["status"])
        return {"ok": result["ok"], **check}

    def read(self, request):
        branch = self._branch(request)
        steps = [self.store.step(branch, request.step_id)] if request.step_id else self.store.steps(branch)
        return {
            "ok": True,
            "branch": branch,
            "steps": steps[-request.limit :],
            "total_steps": len(steps),
            "checks": self.store.checks(branch),
        }

    async def compare(self, request):
        left_branch = self.store.branch(request.derivation_id, request.left_branch)
        right_branch = self.store.branch(request.derivation_id, request.right_branch)
        left = self.store.step(left_branch, request.left_step_id)
        right = self.store.step(right_branch, request.right_step_id)
        if left["stale"] or right["stale"]:
            return {"ok": True, "status": "stale_context"}
        hasher = math_signature if request.ignore_text_assumptions else signature
        if hasher(left_branch["context"]) != hasher(right_branch["context"]):
            return {
                "ok": True,
                "status": "conditions_differ",
                "left": left_branch["context"],
                "right": right_branch["context"],
            }
        outcome = await self.executor.run(
            {
                "action": "compare",
                "left": left,
                "right": right,
                "context": left_branch["context"],
                "check_solution_set": request.check_solution_set,
            }
        )
        cur_left_branch = self.store.branch(request.derivation_id, request.left_branch)
        cur_right_branch = self.store.branch(request.derivation_id, request.right_branch)
        if (
            cur_left_branch["revision"] != left_branch["revision"]
            or cur_right_branch["revision"] != right_branch["revision"]
            or self.store.step(cur_left_branch, request.left_step_id)["stale"]
            or self.store.step(cur_right_branch, request.right_step_id)["stale"]
        ):
            return {
                "ok": True,
                "status": "stale_context",
                "reason": "Branch context changed during comparison; recompute under the current context",
            }
        check = self.store.record_check(
            cur_left_branch,
            {
                "kind": "branch_comparison",
                "left_step": left["id"],
                "right_step": right["id"],
                **outcome.get("data", {}),
            },
        )
        return {"ok": outcome["ok"], **check, "execution": {k: v for k, v in outcome.items() if k != "data"}}

    def export(self, request):
        branch = self._branch(request)
        steps = self.store.steps(branch)
        checks = self.store.checks(branch)
        content, selected_steps = render_export(
            branch,
            steps,
            checks,
            request.format,
            include_stale=request.include_stale,
            step_ids=request.step_ids,
            standalone=request.standalone,
        )
        written_path = None
        if request.output_path:
            target = resolve_output_path(request.output_path, self.store.path.parent)
            target.write_text(content, encoding="utf-8")
            written_path = str(target)
        calc_ids = {step["id"] for step in selected_steps if step.get("kind") == "calculation"}
        calc_count = len(calc_ids)
        verified_statuses = {
            "symbolically_checked",
            "numerically_checked",
            "smt_proved",
            "ode_residual_checked",
            "pde_residual_checked",
            "solution_residuals_checked",
            "dimensionally_consistent",
        }
        verified_count = sum(
            1
            for check in checks
            if check.get("step_id") in calc_ids and check.get("status") in verified_statuses
        )
        warnings = []
        if selected_steps and calc_count == 0:
            warnings.append(
                "Report contains 0 symbolic_math calculation steps (only unverified record_step notes). "
                "Use symbolic_math + verify_step to compute and verify mathematical derivations."
            )
        elif calc_count > 0 and verified_count == 0:
            warnings.append(
                "Report has 0 passed verify_step checks; call verify_step on pivotal symbolic_math steps."
            )
        result = {
            "ok": True,
            "api_version": API_VERSION,
            "derivation_id": branch["derivation_id"],
            "branch_id": branch["branch_id"],
            "format": request.format,
            "step_count": len(selected_steps),
            "calculation_count": calc_count,
            "check_count": len(checks),
            "verified_count": verified_count,
            "bytes": len(content.encode("utf-8")),
            "written_path": written_path,
        }
        if warnings:
            result["warnings"] = warnings
        if request.include_content:
            result["content"] = content
        return result
