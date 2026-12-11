"""Check the installed wheel and console entrypoint, without a source-path fallback."""

import asyncio
import json
import os
import sysconfig
import tempfile
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters


async def main():
    import math_agent

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    executable = Path(sysconfig.get_path("scripts")) / (
        "mechanics-mcp.exe" if os.name == "nt" else "mechanics-mcp"
    )
    with tempfile.TemporaryDirectory() as directory:
        env["MATH_MCP_DATA_DIR"] = directory
        parameters = StdioServerParameters(command=str(executable), cwd=directory, env=env)
        async with Client(parameters, read_timeout_seconds=45) as client:

            async def call(name, request):
                response = await client.call_tool(name, {"request": request})
                if response.is_error:
                    raise RuntimeError(str(response.content))
                return response.structured_content or json.loads(
                    next(b.text for b in response.content if hasattr(b, "text"))
                )

            tools = await client.list_tools()
            assert len(tools.tools) == 7, tools
            context = await call(
                "derivation_context", {"action": "create", "problem": "Installed package smoke"}
            )
            derivative = await call(
                "symbolic_math",
                {
                    "derivation_id": context["derivation_id"],
                    "operation": "diff",
                    "expression": "x**3",
                    "parameters": {"variable": "x"},
                },
            )
            assert derivative["output"]["value"] == "3*x**2", derivative
            verification = await call(
                "verify_step",
                {
                    "derivation_id": context["derivation_id"],
                    "step_id": derivative["step_id"],
                    "reference": "3*x**2",
                },
            )
            assert verification["status"] == "symbolically_checked", verification
        print(
            json.dumps({"package_path": math_agent.__file__, "tools": len(tools.tools), "status": "passed"})
        )


if __name__ == "__main__":
    asyncio.run(main())
