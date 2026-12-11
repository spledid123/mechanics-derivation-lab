"""Derive an upwind/central explicit step condition over MCP, without simulation."""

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
                "PYTHONPATH": str(ROOT / "src"),
                "MATH_MCP_DATA_DIR": tmpdir,
            },
        )
        async with Client(parameters, read_timeout_seconds=45) as client:

            async def call(name, request):
                result = await client.call_tool(name, {"request": request})
                if result.is_error:
                    raise RuntimeError(str(result.content))
                return result.structured_content or json.loads(
                    next(b.text for b in result.content if hasattr(b, "text"))
                )

            created = await call(
                "derivation_context",
                {
                    "action": "create",
                    "problem": "u_t+U*u_x=D*u_xx: explicit upwind advection and central diffusion",
                    "symbols": {
                        **{name: {"properties": {"positive": True}} for name in ["U", "D", "dx"]},
                        **{name: {"properties": {"nonnegative": True}} for name in ["C", "r"]},
                        "dt": {"properties": {"real": True}},
                        "z": {"properties": {"real": True}},
                    },
                    "constraints": ["0 <= z <= 1"],
                    "assumptions": [
                        "uniform infinite or periodic grid",
                        "U,D,dx>0",
                        "forward Euler in time",
                        "C=U*dt/dx, r=D*dt/dx**2, z=sin(theta/2)**2 in [0,1]",
                    ],
                },
            )
            scope = {"derivation_id": created["derivation_id"]}
            weights = await call(
                "symbolic_math",
                {
                    **scope,
                    "operation": "finite_diff_weights",
                    "parameters": {"order": 2, "points": ["-dx", "0", "dx"], "point": "0"},
                },
            )
            weights_check = await call("verify_step", {**scope, "step_id": weights["step_id"]})
            ansatz = await call(
                "record_step",
                {
                    **scope,
                    "kind": "modeling",
                    "description": "Fourier ansatz gives Re(G)=1-2*(C+2*r)*z and Im(G)=-C*sin(theta). Then |G|**2 is the following quadratic. This ansatz and z interval are host reasoning.",
                },
            )
            g2 = "(1-2*(C+2*r)*z)**2+4*C**2*z*(1-z)"
            amplification = await call("symbolic_math", {**scope, "operation": "expand", "expression": g2})
            gap = await call(
                "symbolic_math",
                {**scope, "operation": "factor", "expression": "1-z+z*(1-2*C-4*r)**2-(" + g2 + ")"},
            )
            gap_check = await call(
                "verify_step", {**scope, "step_id": gap["step_id"], "reference": "16*r*(C+r)*z*(1-z)"}
            )
            argument = await call(
                "record_step",
                {
                    **scope,
                    "kind": "inference",
                    "depends_on": [ansatz["step_id"], amplification["step_id"], gap["step_id"]],
                    "description": "For C,r>=0 and z in [0,1], the nonnegative chord gap bounds |G|**2 by interpolation between 1 and (1-2*C-4*r)**2. Nyquist z=1 also makes |1-2*C-4*r|<=1 necessary. Hence C+2*r<=1 is necessary and sufficient under these grid/parameter conditions.",
                },
            )
            condition = await call(
                "symbolic_math",
                {
                    **scope,
                    "operation": "reduce_inequalities",
                    "expression": "[dt>=0, U*dt/dx+2*D*dt/dx**2<=1]",
                    "parameters": {"variables": ["dt"]},
                },
            )
            report = {
                "kind": "deterministic_MCP_replay_not_model_evaluation",
                "derivation_id": created["derivation_id"],
                "stencil": weights,
                "stencil_check": weights_check,
                "amplification_squared": amplification,
                "chord_gap": gap,
                "chord_gap_check": gap_check,
                "interval_argument": argument,
                "time_step_condition": condition,
                "scheme": "u_j_next=(1-C-2*r)*u_j+(C+r)*u_left+r*u_right",
                "conclusion": "0 <= dt <= dx**2/(U*dx+2*D)",
                "simulation_executed": False,
            }
            if output_path:
                Path(output_path).write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            print(
                json.dumps(
                    {
                        "condition": condition["output"]["value"],
                        "stencil_check": weights_check["status"],
                        "gap_check": gap_check["status"],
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
