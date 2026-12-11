"""Real SDK clients: in-memory and subprocess stdio, including parallel calls."""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["PYTHONPATH"] = str(ROOT / "src")

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from math_agent.server import create_server

TOOLS = {
    "derivation_context",
    "symbolic_math",
    "record_step",
    "verify_step",
    "read_derivation",
    "compare_derivations",
    "export_derivation",
}


def content(result):
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(next(block.text for block in result.content if hasattr(block, "text")))


class MCPProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    async def test_schema_discovery_validation_and_error(self):
        server = create_server(Path(self.directory.name) / "state.db")
        async with Client(server) as client:
            listed = await client.list_tools()
            self.assertEqual({tool.name for tool in listed.tools}, TOOLS)
            created = await client.call_tool(
                "derivation_context", {"request": {"action": "create", "problem": "test"}}
            )
            self.assertFalse(created.is_error, created)
            derivation = content(created)["derivation_id"]
            invalid = await client.call_tool(
                "symbolic_math",
                {
                    "request": {
                        "derivation_id": derivation,
                        "operation": "simplify",
                        "expression": "__import__('os')",
                    }
                },
            )
            self.assertTrue(invalid.is_error)
            malformed = await client.call_tool(
                "symbolic_math",
                {
                    "request": {
                        "derivation_id": derivation,
                        "operation": "execute_arbitrary_python",
                        "expression": "1",
                    }
                },
            )
            self.assertTrue(malformed.is_error)

    async def test_documentation_resources(self):
        server = create_server(Path(self.directory.name) / "docs.db")
        async with Client(server) as client:
            listed = await client.list_resources()
            self.assertEqual(
                {str(resource.uri) for resource in listed.resources},
                {
                    "math-docs://design",
                    "math-docs://host-instructions",
                    "math-docs://reuse",
                    "math-docs://validation",
                },
            )
            read = await client.read_resource("math-docs://host-instructions")
            self.assertIn("给宿主 Agent 的使用说明", read.contents[0].text[:200])

    async def test_stdio_parallel_trajectory_and_persisted_read(self):
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "math_agent.server"],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "MATH_MCP_DATA_DIR": self.directory.name},
        )
        async with Client(parameters, read_timeout_seconds=40) as client:
            listed = await client.list_tools()
            self.assertEqual({tool.name for tool in listed.tools}, TOOLS)
            response = await client.call_tool(
                "derivation_context",
                {
                    "request": {
                        "action": "create",
                        "problem": "Compare parallel-plate flow derivations",
                        "symbols": {
                            "h": {"unit": "m", "properties": {"positive": True}},
                            "mu": {"unit": "Pa*s", "properties": {"positive": True}},
                            "p_x": {"unit": "Pa/m", "properties": {"real": True}},
                            "y": {"unit": "m", "properties": {"real": True}},
                        },
                        "boundary_conditions": ["total gap h", "no slip at y=0,h"],
                    }
                },
            )
            derivation = content(response)["derivation_id"]
            for branch in ["integration", "reference"]:
                await client.call_tool(
                    "derivation_context",
                    {"request": {"action": "fork", "derivation_id": derivation, "branch_id": branch}},
                )

            async def calculate(branch, operation, expression, params=None):
                result = await client.call_tool(
                    "symbolic_math",
                    {
                        "request": {
                            "derivation_id": derivation,
                            "branch_id": branch,
                            "operation": operation,
                            "expression": expression,
                            "parameters": params or {},
                        }
                    },
                )
                self.assertFalse(result.is_error, result)
                return content(result)

            left, right = await asyncio.gather(
                calculate(
                    "integration",
                    "integrate",
                    "p_x*y*(y-h)/(2*mu)",
                    {"variable": "y", "lower": "0", "upper": "h"},
                ),
                calculate("reference", "simplify", "-p_x*h**3/(12*mu)"),
            )
            comparison = await client.call_tool(
                "compare_derivations",
                {
                    "request": {
                        "derivation_id": derivation,
                        "left_branch": "integration",
                        "right_branch": "reference",
                        "left_step_id": left["step_id"],
                        "right_step_id": right["step_id"],
                    }
                },
            )
            self.assertEqual(content(comparison)["status"], "symbolically_checked")
            self.assertFalse(left["stale"])
        # A new stdio server reads the same scoped state, without a current-session singleton.
        async with Client(parameters, read_timeout_seconds=40) as client:
            restored = await client.call_tool(
                "read_derivation", {"request": {"derivation_id": derivation, "branch_id": "integration"}}
            )
            self.assertEqual(content(restored)["total_steps"], 1)


if __name__ == "__main__":
    unittest.main()
