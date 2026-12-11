"""Replay two parallel mathematical paths through a real stdio MCP connection."""

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]


async def run(output_path=None):
    with tempfile.TemporaryDirectory() as tmpdir:
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "math_agent.server"],
            cwd=ROOT,
            env={
                **os.environ,
                "MATH_MCP_DATA_DIR": tmpdir,
                "PYTHONPATH": str(ROOT / "src"),
            },
        )
        async with Client(parameters, read_timeout_seconds=45) as client:

            async def call(name, request):
                result = await client.call_tool(name, {"request": request})
                if result.is_error:
                    raise RuntimeError(str(result.content))
                if result.structured_content is not None:
                    return result.structured_content
                return json.loads(next(block.text for block in result.content if hasattr(block, "text")))

            created = await call(
                "derivation_context",
                {
                    "action": "create",
                    "problem": "Parallel-plate flow by momentum and dissipation",
                    "symbols": {
                        "mu": {"unit": "Pa*s", "properties": {"positive": True}},
                        "h": {"unit": "m", "properties": {"positive": True}},
                        "p_x": {"unit": "Pa/m", "properties": {"real": True}},
                        "y": {"unit": "m", "properties": {"real": True}},
                        "v": {"kind": "function", "unit": "m/s"},
                    },
                    "assumptions": ["steady fully developed Newtonian flow"],
                    "boundary_conditions": ["total gap h", "v(0)=v(h)=0"],
                },
            )
            derivation = created["derivation_id"]
            for branch in ["momentum", "variation"]:
                await call(
                    "derivation_context", {"action": "fork", "derivation_id": derivation, "branch_id": branch}
                )

            async def path(branch):
                scope = {"derivation_id": derivation, "branch_id": branch}
                if branch == "variation":
                    equation = await call(
                        "symbolic_math",
                        {
                            **scope,
                            "operation": "euler_equations",
                            "expression": "mu*diff(v(y),y)**2/2+p_x*v(y)",
                            "parameters": {"functions": ["v(y)"], "variables": ["y"]},
                        },
                    )
                    equation_source = {"expression_id": equation["output"]["expression_ids"][0]}
                else:
                    equation_source = {"expression": "Eq(mu*diff(v(y),y,2),p_x)"}
                velocity = await call(
                    "symbolic_math",
                    {
                        **scope,
                        "operation": "dsolve",
                        **equation_source,
                        "parameters": {"ics": {"v(0)": "0", "v(h)": "0"}},
                    },
                )
                checked = await call("verify_step", {**scope, "step_id": velocity["step_id"]})
                flux = await call(
                    "symbolic_math",
                    {
                        **scope,
                        "operation": "integrate",
                        "expression_id": velocity["output"]["expression_ids"][0],
                        "expression_part": "rhs",
                        "parameters": {"variable": "y", "lower": "0", "upper": "h"},
                    },
                )
                return {"velocity": velocity, "velocity_check": checked, "flux": flux}

            left, right = await asyncio.gather(path("momentum"), path("variation"))
            comparison = await call(
                "compare_derivations",
                {
                    "derivation_id": derivation,
                    "left_branch": "momentum",
                    "right_branch": "variation",
                    "left_step_id": left["flux"]["step_id"],
                    "right_step_id": right["flux"]["step_id"],
                },
            )
            result = {
                "kind": "deterministic_MCP_replay_not_model_evaluation",
                "derivation_id": derivation,
                "momentum": left,
                "variation": right,
                "comparison": comparison,
            }
            if output_path:
                Path(output_path).write_text(
                    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            print(
                json.dumps(
                    {
                        "left_flux": left["flux"]["output"]["value"],
                        "right_flux": right["flux"]["output"]["value"],
                        "comparison": comparison["status"],
                    }
                )
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", help="Optional path to save full JSON trajectory")
    args = parser.parse_args()
    asyncio.run(run(args.output))


if __name__ == "__main__":
    main()
